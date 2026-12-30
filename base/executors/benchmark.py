# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Host-side planner and executor for original FlagPerf Base Benchmarks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

from benchmark_monitor import (
    create_usage_monitor,
    finalize_benchmark_monitor_safely,
    monitor_policy,
    prepare_benchmark_event_exchange,
    resolve_monitor_targets,
    write_monitor_terminal_summary,
)
from generate_benchmark_report import (
    REPORT_SCHEMA_VERSION as BENCHMARK_REPORT_SCHEMA_VERSION,
    generate_and_record as generate_and_record_benchmark_report,
)
from executors.progress import RunProgress
from executors.common import (
    BASE_DIR,
    DEFAULT_HOST_CONFIG,
    BaseRunContext,
    ConfigurationError,
    DeviceLease,
    context_record,
    load_host_config,
    parse_id_spec,
    runtime_lock_record,
    run_timestamp,
    utc_now,
    validate_runtime_identity,
    write_json,
)
from executors.host import docker_inspect
from base.vendors.registry import get_provider
from benchmarks.case_assets import resolve_case_assets, portable_assets


def run_host_preflight(result_dir, config, context, *, label="host-preflight"):
    return get_provider(config["vendor"]).preflight(result_dir, config, context, label=label)


def request_assets(request, config=None):
    if config is None:
        _, config = load_host_config(request.context.config)
    return resolve_case_assets(BASE_DIR, request.case, config["vendor"], request.case_config)


RESULT_RE = re.compile(
    r"^\[FlagPerf Result\]Rank\s+(?P<rank>\d+)(?:'s)?\s+"
    r"(?P<metric>[^=]+)=(?P<value>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
    r"(?P<unit>[A-Za-z/]+)\s*$"
)
SAFE_CASE_RE = re.compile(r"[A-Za-z0-9_.:-]+")
HIGH_RISK_CASES = {"main_memory-capacity"}


def add_cli_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config", type=Path,
        default=DEFAULT_HOST_CONFIG,
        help="vendor host/runtime profile",
    )
    parser.add_argument("--case", required=True, help="Base Benchmark Case name")
    parser.add_argument(
        "--case-config", type=Path,
        help="read-only Case YAML override merged after vendor and chip layers",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--physical-device-ids", help="host physical device IDs/ranges")
    selection.add_argument(
        "--npu-ids", help="physical NPU IDs/ranges, for example 7 or 1-3",
    )
    selection.add_argument(
        "--device-ids", help="logical Device IDs/ranges, for example 14,15",
    )
    parser.add_argument(
        "--nproc-per-node", type=int,
        help="torchrun local ranks; defaults to the resolved logical Device count",
    )
    parser.add_argument("--master-port", type=int, default=29721)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--result-root", type=Path)
    parser.add_argument("--result-dir", type=Path)
    parser.add_argument("--privilege-command", default="")
    parser.add_argument("--reservation-end")
    parser.add_argument("--reservation-reference")
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--monitor", choices=("on", "off"), default="on",
        help=(
            "collect selected-device vendor usage evidence; enabled by "
            "default and independently statused"
        ),
    )
    parser.add_argument(
        "--allow-privileged-root", action="store_true",
        help="allow the locked Benchmark container to run privileged as root",
    )
    parser.add_argument(
        "--allow-high-risk-case", action="store_true",
        help="allow capacity/OOM/long-running Cases classified as high risk",
    )
    parser.add_argument(
        "--execution", choices=("docker", "container", "local"), default="docker",
        help=(
            "execution mode: docker (launch locked image), container (exec into an "
            "already-running non-privileged container), or local (run in current Python environment)"
        ),
    )
    parser.add_argument(
        "--container",
        help="running container name or ID (required with --execution container)",
    )
    parser.add_argument(
        "--perf-path-in-container",
        help=(
            "path to FlagPerf/base inside --container; auto-detected from bind mounts "
            "or staged into /tmp when omitted"
        ),
    )
    parser.add_argument(
        "--result-dir-in-container",
        help=(
            "writable container path mapped to the host result directory; auto-detected "
            "from bind mounts or staged and copied back when omitted"
        ),
    )
    parser.add_argument(
        "--cann-env", default="/usr/local/Ascend/ascend-toolkit/set_env.sh",
        help="optional Ascend CANN set_env.sh sourced when present in container/local modes",
    )
    parser.add_argument(
        "--allow-candidate-runtime", action="store_true",
        help=(
            "allow an unvalidated runtime image for bounded candidate testing; "
            "does not promote the image"
        ),
    )


@dataclass(frozen=True)
class BenchmarkRunRequest:
    context: BaseRunContext
    case: str
    case_config: Path | None
    nproc_per_node: int | None
    master_port: int
    log_level: str
    allow_privileged_root: bool
    allow_high_risk_case: bool
    monitor: str = "on"
    allow_candidate_runtime: bool = False
    result_dir: Path | None = None
    privilege_command: str = ""
    reservation_end: str | None = None
    reservation_reference: str | None = None
    execution: str = "docker"
    container: str | None = None
    perf_path_in_container: str | None = None
    result_dir_in_container: str | None = None
    cann_env: str = "/usr/local/Ascend/ascend-toolkit/set_env.sh"

    @classmethod
    def from_namespace(cls, args: argparse.Namespace) -> "BenchmarkRunRequest":
        return cls(
            context=BaseRunContext(
                config=args.config,
                npu_ids=args.npu_ids,
                device_ids=args.device_ids,
                physical_device_ids=args.physical_device_ids,
                result_root=args.result_root,
                timeout=args.timeout,
                dry_run=args.dry_run,
            ),
            case=args.case,
            case_config=args.case_config,
            nproc_per_node=args.nproc_per_node,
            master_port=args.master_port,
            log_level=args.log_level,
            allow_privileged_root=args.allow_privileged_root,
            allow_high_risk_case=args.allow_high_risk_case,
            monitor=args.monitor,
            allow_candidate_runtime=args.allow_candidate_runtime,
            result_dir=getattr(args, "result_dir", None),
            privilege_command=getattr(args, "privilege_command", ""),
            reservation_end=getattr(args, "reservation_end", None),
            reservation_reference=getattr(args, "reservation_reference", None),
            execution=getattr(args, "execution", "docker"),
            container=getattr(args, "container", None),
            perf_path_in_container=getattr(args, "perf_path_in_container", None),
            result_dir_in_container=getattr(args, "result_dir_in_container", None),
            cann_env=getattr(args, "cann_env", "/usr/local/Ascend/ascend-toolkit/set_env.sh"),
        )

    def validate(self) -> None:
        self.context.validate(require_selection=True)
        if self.execution not in ("docker", "container", "local"):
            raise ConfigurationError(f"unsupported --execution mode: {self.execution!r}")
        if self.execution == "container":
            if not (self.container and self.container.strip()):
                raise ConfigurationError("--execution container requires --container <name>")
        else:
            if self.container:
                raise ConfigurationError("--container is only valid with --execution container")
            if self.perf_path_in_container or self.result_dir_in_container:
                raise ConfigurationError(
                    "--perf-path-in-container and --result-dir-in-container require --execution container"
                )
        if self.execution == "local" and (
            self.context.npu_ids is not None or self.context.physical_device_ids is not None
        ):
            raise ConfigurationError(
                "--execution local requires --device-ids with environment-visible logical IDs (for example 0 or 0,1)"
            )
        if not SAFE_CASE_RE.fullmatch(self.case):
            raise ConfigurationError(f"invalid Benchmark Case name: {self.case!r}")
        case_name = self.case.split(":", 1)[0]
        case_dir = BASE_DIR / "benchmarks" / case_name
        if not case_dir.is_dir():
            raise ConfigurationError(f"Benchmark Case does not exist: {case_name}")
        if self.case_config is not None and not self.case_config.expanduser().is_file():
            raise ConfigurationError(
                f"Benchmark Case override does not exist: {self.case_config}"
            )
        if self.nproc_per_node is not None and self.nproc_per_node <= 0:
            raise ConfigurationError("--nproc-per-node must be positive")
        if not 1 <= self.master_port <= 65535:
            raise ConfigurationError("--master-port must be between 1 and 65535")
        if self.monitor not in ("on", "off"):
            raise ConfigurationError("--monitor must be on or off")
        if case_name in HIGH_RISK_CASES and not self.allow_high_risk_case:
            raise ConfigurationError(
                f"Benchmark Case {self.case} is high risk; explicitly pass "
                "--allow-high-risk-case after reserving an isolated device"
            )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def case_runtime_requirement_record(
    request: BenchmarkRunRequest,
) -> dict[str, Any] | None:
    assets = request_assets(request)
    return {**assets["requirement_files"][-1],
            "sources": assets["requirement_files"], "requirements": assets["requirements"]}


def validate_case_runtime_requirements(
    request: BenchmarkRunRequest,
    config: dict[str, Any],
    record: dict[str, Any] | None,
) -> None:
    if record is None:
        return
    requirements = record["requirements"]
    if requirements.get("supported") is False:
        return
    if getattr(request, "execution", "docker") == "docker":
        required_profile = requirements.get("runtime_profile")
        provider = get_provider(config["vendor"])
        actual_profile = config.get("runtime_profile", provider.default_runtime_profile)
        compatible = getattr(provider, "compatible_runtime_profiles", lambda p: (p,))(required_profile)
        if required_profile and actual_profile not in compatible:
            raise ConfigurationError(
                f"Benchmark Case {request.case} requires runtime profile "
                f"{required_profile!r}, got {actual_profile!r}; use the dedicated "
                "communication host config"
            )
        required_role = requirements.get("runtime_role")
        actual_role = config.get("runtime_role", "operator")
        if required_role and actual_role != required_role:
            raise ConfigurationError(
                f"Benchmark Case {request.case} requires runtime role "
                f"{required_role!r}, got {actual_role!r}"
            )
    process_scope = requirements.get("process_scope", {})
    exact_nproc = process_scope.get("nproc_per_node")
    if request.nproc_per_node is not None and exact_nproc is not None:
        if request.nproc_per_node != exact_nproc:
            raise ConfigurationError(
                f"Benchmark Case {request.case} requires exactly {exact_nproc} "
                f"local ranks, got {request.nproc_per_node}"
            )
    minimum = process_scope.get("min_nproc_per_node")
    if minimum is not None and request.nproc_per_node is not None and request.nproc_per_node < minimum:
        raise ConfigurationError(f"Benchmark Case {request.case} requires at least {minimum} local ranks")
    maximum = process_scope.get("max_nproc_per_node")
    if maximum is not None and request.nproc_per_node is not None and request.nproc_per_node > maximum:
        raise ConfigurationError(f"Benchmark Case {request.case} permits at most {maximum} local ranks")
    requires_override = requirements.get(
        "requires_case_override",
        requirements.get("candidate_requires_case_override", False),
    )
    if requires_override is True and request.case_config is None:
        raise ConfigurationError(
            f"Benchmark Case {request.case} requires an explicit bounded "
            "--case-config under its communication runtime contract"
        )
    allowed_configs = requirements.get(
        "allowed_case_configs",
        requirements.get("candidate_allowed_case_configs", []),
    )
    if request.case_config is not None and allowed_configs:
        actual_sha256 = sha256(request.case_config.expanduser().resolve())
        allowed_sha256 = {
            item.get("sha256")
            for item in allowed_configs
            if isinstance(item, dict) and isinstance(item.get("sha256"), str)
        }
        if actual_sha256 not in allowed_sha256:
            raise ConfigurationError(
                f"Benchmark Case {request.case} override is not in "
                "the repository-owned bounded configuration allowlist"
            )


def validate_resolved_process_scope(
    case: str, record: dict[str, Any] | None, *, nnodes: int, nproc: int,
) -> None:
    if record is None:
        return
    process_scope = record["requirements"].get("process_scope", {})
    minimum = process_scope.get("min_nproc_per_node")
    if minimum is not None and nproc < minimum:
        raise ConfigurationError(f"Benchmark Case {case} requires at least {minimum} local ranks")
    maximum = process_scope.get("max_nproc_per_node")
    if maximum is not None and nproc > maximum:
        raise ConfigurationError(f"Benchmark Case {case} permits at most {maximum} local ranks")
    for field, actual in (("nnodes", nnodes), ("nproc_per_node", nproc)):
        expected = process_scope.get(field)
        if expected is not None and actual != expected:
            raise ConfigurationError(
                f"Benchmark Case {case} requires {field}={expected}, got {actual}"
            )


def case_configuration_records(request: BenchmarkRunRequest) -> dict[str, Any]:
    return request_assets(request)["configurations"]


def snapshot_case_configuration(
    request: BenchmarkRunRequest, result_dir: Path,
) -> dict[str, Any]:
    """Preserve exact Case YAML inputs inside the immutable run evidence."""
    records = case_configuration_records(request)
    snapshot_dir = result_dir / "case-config"
    for label, record in records.items():
        source = Path(record["path"])
        destination = snapshot_dir / f"{label}.yaml"
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_bytes(source.read_bytes())
        temporary.replace(destination)
        if sha256(destination) != record["sha256"]:
            raise RuntimeError(f"Case configuration snapshot hash changed: {source}")
        record["artifact_path"] = destination.relative_to(result_dir).as_posix()
    return records


def parse_benchmark_results(text: str, expected_ranks: int) -> dict[str, Any]:
    metrics: list[dict[str, Any]] = []
    for line in text.splitlines():
        match = RESULT_RE.match(line.strip())
        if match:
            metrics.append({
                "rank": int(match.group("rank")),
                "metric": match.group("metric"),
                "value": float(match.group("value")),
                "unit": match.group("unit"),
                "raw": line,
            })
    observed = sorted({item["rank"] for item in metrics})
    expected = list(range(expected_ranks))
    if observed == expected:
        status = "passed"
    elif observed:
        status = "partial"
    else:
        status = "failed"
    return {
        "schema_version": 1,
        "status": status,
        "expected_ranks": expected,
        "observed_ranks": observed,
        "missing_ranks": sorted(set(expected) - set(observed)),
        "metrics": metrics,
    }


def aggregate_benchmark_status(
    execution_status: str,
    measurement_status: str,
    monitoring_status: str,
    *,
    monitor_enabled: bool,
) -> str:
    """Keep measurement failure fatal and requested monitor gaps partial."""
    if execution_status == "failed" or measurement_status == "failed":
        return "failed"
    if (
        measurement_status == "partial"
        or (monitor_enabled and monitoring_status != "passed")
    ):
        return "partial"
    return "passed"


def generate_benchmark_report(result_dir: Path) -> dict[str, Any]:
    """Compatibility import for existing callers of the executor module."""
    return generate_and_record_benchmark_report(result_dir)


def docker_inspect_container(container: str) -> dict[str, Any]:
    proc = subprocess.run(
        ["docker", "inspect", container],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"docker inspect failed for container {container}: {proc.stderr.strip()}"
        )
    records = json.loads(proc.stdout)
    if not isinstance(records, list) or not records:
        raise RuntimeError(f"docker inspect returned no container metadata for {container}")
    return records[0]


def _container_bind_path(
    host_path: Path,
    mounts: list[dict[str, Any]],
    *,
    require_rw: bool = False,
) -> str | None:
    resolved = host_path.expanduser().resolve()
    best: tuple[int, str] | None = None
    for mount in mounts:
        if not isinstance(mount, dict) or mount.get("Type") != "bind":
            continue
        if require_rw and mount.get("RW") is False:
            continue
        src = mount.get("Source")
        dst = mount.get("Destination")
        if not isinstance(src, str) or not isinstance(dst, str):
            continue
        src_path = Path(src).resolve()
        try:
            rel = resolved.relative_to(src_path)
        except ValueError:
            continue
        mapped = dst.rstrip("/") or "/"
        if rel.parts:
            mapped = mapped.rstrip("/") + "/" + rel.as_posix()
        score = len(src_path.parts)
        if best is None or score > best[0]:
            best = (score, mapped)
    return best[1] if best is not None else None


def _container_mapped_ascend_dies(container_info: dict[str, Any]) -> list[int] | None:
    host_cfg = container_info.get("HostConfig") or {}
    if host_cfg.get("Privileged"):
        return None
    dies: set[int] = set()
    for dev in host_cfg.get("Devices") or []:
        if not isinstance(dev, dict):
            continue
        for key in ("PathOnHost", "PathInContainer"):
            val = dev.get(key)
            if isinstance(val, str):
                match = re.fullmatch(r"/dev/davinci(\d+)", val)
                if match:
                    dies.add(int(match.group(1)))
                    break
    return sorted(dies) if dies else None


def _resolve_container_visible_devices(
    selected_ids: list[int],
    mapped_dies: list[int] | None,
    *,
    privileged: bool,
) -> str:
    if mapped_dies is not None:
        missing = [die for die in selected_ids if die not in mapped_dies]
        if missing:
            raise ConfigurationError(
                f"selected Ascend dies {missing} are not mapped into target container "
                f"(container maps /dev/davinci* dies {mapped_dies})"
            )
        return ",".join(str(mapped_dies.index(die)) for die in selected_ids)
    if privileged:
        return ",".join(map(str, selected_ids))
    return ",".join(str(i) for i in range(len(selected_ids)))


def _non_docker_env(
    vendor: str,
    config: dict[str, Any],
    static_plan: dict[str, Any],
    *,
    visible_devices: str,
    nproc: int,
) -> dict[str, str]:
    env: dict[str, str] = {
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        "DO_NOT_TRACK": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if vendor == "ascend":
        env.update({
            "ASCEND_RT_VISIBLE_DEVICES": visible_devices,
            "GEMS_VENDOR": "ascend",
            "TRITON_ENABLE_TASKQUEUE": "false",
            "TRITON_CACHE_DIR": "/tmp/flagrt-cache/triton",
            "FLAGOS_LOG_FALLBACK": "1",
            "HCCL_WHITELIST_DISABLE": "1",
        })
        reqs = (static_plan.get("runtime_requirements") or {}).get("requirements") or {}
        if (
            config.get("runtime_profile") == "torch_fl_2.10_flagcx"
            or reqs.get("runtime_profile") == "torch_fl_2.10_flagcx"
            or reqs.get("runtime_role") == "communication"
            or nproc > 1
        ):
            env["FLAGCX_TORCH_BACKEND"] = "flagos"
    for key, value in sorted((config.get("runtime_environment") or {}).items()):
        env[str(key)] = str(value)
    return env


def _stage_base_into_container(container: str, run_id: str) -> tuple[str, str]:
    stage_root = f"/tmp/flagperf-base-{run_id}"
    stage_base = f"{stage_root}/base"
    tar_in_container = f"/tmp/flagperf-base-{run_id}.tar"
    excluded = {"result", "results", "__pycache__", ".git", ".pytest_cache"}

    def _filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(info.name).parts
        if any(part in excluded for part in parts) or info.name.endswith(".pyc"):
            return None
        return info

    with tempfile.NamedTemporaryFile(prefix="flagperf-base-", suffix=".tar", delete=False) as tmp:
        tar_path = Path(tmp.name)
    try:
        with tarfile.open(tar_path, "w") as archive:
            archive.add(BASE_DIR, arcname=".", filter=_filter)
        subprocess.run(
            ["docker", "cp", str(tar_path), f"{container}:{tar_in_container}"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        subprocess.run(
            [
                "docker", "exec", container, "bash", "-ec",
                f"mkdir -p {shlex.quote(stage_base)} && "
                f"tar -xf {shlex.quote(tar_in_container)} -C {shlex.quote(stage_base)} && "
                f"rm -f {shlex.quote(tar_in_container)}",
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    finally:
        tar_path.unlink(missing_ok=True)
    return stage_root, stage_base


def _stage_results_in_container(
    container: str,
    run_id: str,
    result_dir: Path,
    case_name: str,
    *,
    monitor_events: bool,
) -> str:
    stage_results = f"/tmp/flagperf-results-{run_id}"
    sub_dir = f"{stage_results}/{case_name}/127.0.0.1_noderank0"
    mkdir_cmd = f"mkdir -p {shlex.quote(sub_dir)}"
    if monitor_events:
        ev_dir = f"{stage_results}/benchmark-events"
        mkdir_cmd += f" {shlex.quote(ev_dir)} && chmod 1777 {shlex.quote(ev_dir)}"
    subprocess.run(
        ["docker", "exec", container, "bash", "-ec", mkdir_cmd],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    subprocess.run(
        [
            "docker", "cp",
            str(result_dir / "case-assets.json"),
            f"{container}:{stage_results}/case-assets.json",
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return stage_results


def _collect_staged_results(container: str, stage_results: str, result_dir: Path) -> None:
    subprocess.run(
        ["docker", "cp", f"{container}:{stage_results}/.", str(result_dir)],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _cleanup_container_staging(container: str, paths: list[str]) -> None:
    if not paths:
        return
    subprocess.run(
        ["docker", "exec", container, "rm", "-rf", *paths],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


class BenchmarkExecutor:
    def plan(self, request: BenchmarkRunRequest) -> dict[str, Any]:
        request.validate()
        config_path, config = load_host_config(request.context.config)
        provider = get_provider(config["vendor"])
        provider.validate_selection(request.context)
        assets = request_assets(request, config)
        runtime_requirements = case_runtime_requirement_record(request)
        validate_case_runtime_requirements(request, config, runtime_requirements)
        requirements = runtime_requirements["requirements"] if runtime_requirements else {}
        ranks = request.nproc_per_node
        if requirements.get("supported") is not False and getattr(provider, "supports_bounded_benchmark", False):
            # A provider with a fixed physical-to-logical mapping may resolve
            # the process count before any device or container access.
            resolved = provider.validate_benchmark(request, assets)
            if resolved is not None:
                validate_resolved_process_scope(request.case, runtime_requirements, nnodes=1, nproc=resolved)
                ranks = resolved
        applicability = {
            "status": "skipped" if requirements.get("supported") is False else "applicable",
            "reason": requirements.get("unsupported_reason"),
        }
        execution = getattr(request, "execution", "docker")
        if execution == "local":
            image_value = "local-python-environment"
            runtime_identity: dict[str, Any] = {
                "execution_mode": "local",
                "image_id": "externally-managed",
            }
            selection_note = (
                "local mode uses caller-managed device visibility; logical IDs "
                "refer to the current environment"
            )
            permissions: dict[str, Any] = {
                "privileged_root": False,
                "execution_mode": "local",
                "active_dmi": False,
                "candidate_runtime": request.allow_candidate_runtime,
            }
            monitoring = {
                **monitor_policy(False, provider=provider),
                "note": (
                    "host usage monitor is skipped in --execution local; use "
                    "--execution container from host to collect host npu-smi usage"
                ),
            }
        elif execution == "container":
            image_value = f"container:{request.container}"
            runtime_identity = {
                "execution_mode": "container",
                "container": request.container,
                "image_id": "deferred-until-container-inspection",
            }
            selection_note = (
                "physical-to-logical mapping and idle state are resolved by "
                "host preflight; target container device visibility is verified via docker inspect"
            )
            permissions = {
                "privileged_root": False,
                "execution_mode": "container",
                "active_dmi": False,
                "candidate_runtime": request.allow_candidate_runtime,
            }
            monitoring = monitor_policy(request.monitor == "on", provider=provider)
        else:
            image_value = config["image"]
            runtime_identity = {"image_id": "deferred-until-image-inspection"}
            selection_note = (
                "physical-to-logical mapping and idle state are resolved only "
                "by the side-effecting host preflight"
            )
            permissions = {
                "privileged_root": request.allow_privileged_root,
                **provider.container_policy(config),
                "active_dmi": False,
                "candidate_runtime": request.allow_candidate_runtime,
            }
            monitoring = monitor_policy(request.monitor == "on", provider=provider)
        plan_record: dict[str, Any] = {
            "schema_version": 1,
            "kind": "benchmark",
            "execution": execution,
            "mode": "static-dry-run" if request.context.dry_run else "execution",
            "host_config": str(config_path),
            "image": image_value,
            "runtime_identity": runtime_identity,
            "runtime_lock": runtime_lock_record(config.get("runtime_profile"), vendor=provider.name),
            "runtime_requirements": runtime_requirements,
            "applicability": applicability,
            "selection_request": request.context.selection_request(),
            "selection_note": selection_note,
            "case": request.case,
            "vendor": provider.name,
            "vendor_display_name": provider.display_name,
            "case_assets": portable_assets(assets),
            "case_config": assets["configurations"],
            "nproc_per_node": ranks if ranks is not None else "derive-from-resolved-logical-devices",
            "permissions": permissions,
            "monitoring": monitoring,
            "worker": "benchmark_worker.py",
            "context": context_record(request.context),
        }
        if execution == "container":
            plan_record["container"] = request.container
        return plan_record

    def execute(self, request: BenchmarkRunRequest) -> int:
        plan = self.plan(request)
        if request.context.dry_run:
            print(json.dumps(plan, indent=2, sort_keys=True))
            return 0
        if getattr(request, "execution", "docker") in ("container", "local"):
            if request.result_dir is not None and request.context.result_root is not None:
                raise ConfigurationError("choose result-dir or result-root, not both")
            return self._execute(request, plan, result_dir=request.result_dir)
        _, config = load_host_config(request.context.config)
        provider = get_provider(config["vendor"])
        if plan["applicability"]["status"] == "skipped" and getattr(provider, "supports_bounded_benchmark", False):
            if request.result_dir is not None and request.context.result_root is not None:
                raise ConfigurationError("choose result-dir or result-root, not both")
            # Capability rejection must precede Docker, leases, privilege and
            # reservation checks even when callers use the bounded run CLI.
            return self._execute(request, plan, result_dir=request.result_dir)
        if plan["applicability"]["status"] != "skipped" and getattr(provider, "supports_bounded_benchmark", False):
            from executors.bounded_benchmark import execute
            if request.nproc_per_node is None and isinstance(plan["nproc_per_node"], int):
                request = replace(request, nproc_per_node=plan["nproc_per_node"])
            return execute(request, plan, config, provider)
        if request.result_dir is not None or request.privilege_command or request.reservation_end or request.reservation_reference:
            raise ConfigurationError("bounded lifecycle arguments require a supporting provider")
        return self._execute(request, plan)

    def _execute(
        self, request: BenchmarkRunRequest, static_plan: dict[str, Any],
        *, result_dir: Path | None = None,
    ) -> int:
        config_path, config = load_host_config(request.context.config)
        provider = get_provider(config["vendor"])
        execution = getattr(request, "execution", "docker")
        monitor_enabled = (request.monitor == "on") and (execution != "local")
        wall_started = time.perf_counter()
        run_id = "benchmark-" + run_timestamp()
        result_dir = result_dir if result_dir is not None else request.context.resolved_result_root(config) / run_id
        result_dir.mkdir(parents=True, exist_ok=False)
        summary: dict[str, Any] = {
            "schema_version": 3,
            "vendor": provider.name,
            "vendor_display_name": provider.display_name,
            "run_id": run_id,
            "kind": "benchmark",
            "execution": execution,
            "case": request.case,
            "started_at": utc_now(),
            "status": "running",
            "execution_status": "running",
            "measurement_status": "not_started",
            "monitoring_status": (
                "running" if monitor_enabled else "not-run"
            ),
            "host_config": str(config_path),
            "static_plan": static_plan,
            "report_generation": {"status": "not_started"},
        }
        write_json(result_dir / "summary.json", summary)
        if static_plan["applicability"]["status"] == "skipped":
            write_json(result_dir / "resolved-plan.json", static_plan)
            reason = static_plan["applicability"]["reason"]
            summary.update({
                "status": "skipped", "execution_status": "not-run",
                "measurement_status": "not-run", "monitoring_status": "not-run",
                "skip_reason": reason, "finished_at": utc_now(),
                "benchmark_result": "benchmark-result.json",
                "wall_clock_duration_s": round(time.perf_counter() - wall_started, 4),
            })
            write_json(result_dir / "summary.json", summary)
            write_json(result_dir / "benchmark-result.json", {
                "schema_version": 1, "case": request.case, "status": "skipped",
                "skip_reason": reason, "metrics": [],
            })
            generate_benchmark_report(result_dir)
            print(f"SKIPPED: {request.case}: {reason}")
            print(f"Result directory: {result_dir}")
            return 0
        stage = "case-configuration"
        lease = None
        target_container_name: str | None = None
        container_cleanup_paths: list[str] = []
        staged_container_results: str | None = None
        try:
            assets = request_assets(request, config)
            if portable_assets(assets) != static_plan["case_assets"]:
                raise ConfigurationError("case assets changed after static planning")
            stored_case_config = snapshot_case_configuration(request, result_dir)
            write_json(result_dir / "case-assets.json", portable_assets(assets))
            summary["case_config"] = stored_case_config
            write_json(result_dir / "summary.json", summary)

            container_info: dict[str, Any] | None = None
            image_info: dict[str, Any] | None = None
            if execution == "docker":
                stage = "authorization"
                if config.get("requires_privileged_root") and not request.allow_privileged_root:
                    raise ConfigurationError(
                        "this host profile requires a privileged root container; "
                        "review the security impact and pass --allow-privileged-root"
                    )

                stage = "image-inspection"
                image_info = docker_inspect(config["image"])
                runtime_lock = validate_runtime_identity(
                    config, image_info,
                    allow_candidate=request.allow_candidate_runtime,
                )
                summary["runtime"] = {
                    "image": config["image"],
                    "image_id": image_info["Id"],
                    "image_labels": image_info.get("Config", {}).get("Labels") or {},
                    "lock": runtime_lock,
                }
            elif execution == "container":
                stage = "container-inspection"
                assert request.container is not None
                container_info = docker_inspect_container(request.container)
                if not (container_info.get("State") or {}).get("Running"):
                    raise RuntimeError(
                        f"target container is not running: {request.container}"
                    )
                target_container_name = (
                    (container_info.get("Name") or "").lstrip("/") or request.container
                )
                container_image = (
                    (container_info.get("Config") or {}).get("Image")
                    or request.container
                )
                container_image_id = container_info.get("Image") or "unknown"
                summary["runtime"] = {
                    "execution_mode": "container",
                    "container_name": target_container_name,
                    "image": container_image,
                    "image_id": container_image_id,
                    "image_labels": (container_info.get("Config") or {}).get("Labels") or {},
                    "validation": "externally-managed-container",
                }
            else:
                stage = "local-environment"
                summary["runtime"] = {
                    "execution_mode": "local",
                    "image": "local-python-environment",
                    "image_id": "externally-managed",
                    "python": sys.executable,
                    "visibility": {
                        key: val
                        for key, val in os.environ.items()
                        if key.endswith("VISIBLE_DEVICES")
                    },
                }

            bindings = None
            monitor_targets: list[dict[str, Any]] = []
            monitor_target_error = None
            monitor_exchange_error = None

            if execution == "local":
                stage = "local-selection"
                assert request.context.device_ids is not None
                selected_ids = list(
                    parse_id_spec(request.context.device_ids, "logical Device IDs")
                )
                nproc = request.nproc_per_node or len(selected_ids)
                if nproc != len(selected_ids):
                    raise ConfigurationError(
                        "--nproc-per-node must equal the resolved logical Device count: "
                        f"nproc={nproc}, selected={selected_ids}"
                    )
                validate_resolved_process_scope(
                    request.case, static_plan.get("runtime_requirements"),
                    nnodes=1, nproc=nproc,
                )
                selection = {
                    "source": "device-ids",
                    "requested_ids": selected_ids,
                    "selected_device_ids": selected_ids,
                    "execution_mode": "local",
                }
                summary["selection"] = selection
                summary["host_preflight"] = {
                    "status": "externally-managed",
                    "boundary": (
                        "local mode relies on caller-managed device visibility "
                        "and a namespace-local device lease"
                    ),
                }
                summary["monitoring"] = {
                    "status": "not-run",
                    "policy": monitor_policy(False, provider=provider),
                    "targets": [],
                }
            else:
                stage = "host-environment"
                missing = [
                    path for path in config["required_devices"]
                    if not Path(path).exists()
                ]
                if missing:
                    raise RuntimeError(f"required vendor devices are missing: {missing}")

                stage = "host-preflight"
                preflight_path = run_host_preflight(
                    result_dir,
                    config, request.context,
                )
                preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
                selection = preflight.get("selection")
                if not isinstance(selection, dict):
                    raise RuntimeError("host preflight did not return a selection")
                selected_ids = selection.get("selected_device_ids")
                if not isinstance(selected_ids, list) or not selected_ids:
                    raise RuntimeError("host preflight returned an empty selection")
                nproc = request.nproc_per_node or len(selected_ids)
                if nproc != len(selected_ids):
                    raise ConfigurationError(
                        "--nproc-per-node must equal the resolved logical Device count: "
                        f"nproc={nproc}, selected={selected_ids}"
                    )
                validate_resolved_process_scope(
                    request.case, static_plan.get("runtime_requirements"),
                    nnodes=1, nproc=nproc,
                )
                bindings = provider.bindings(preflight, selected_ids)
                selected_nodes = [Path(item.host_device_node) for item in bindings]
                summary["device_bindings"] = [item.record() for item in bindings]
                missing_selected = [str(path) for path in selected_nodes if not path.exists()]
                if missing_selected:
                    raise RuntimeError(
                        f"selected device nodes are missing: {missing_selected}"
                    )
                summary["selection"] = selection
                summary["host_preflight"] = {
                    "path": str(preflight_path.relative_to(result_dir)),
                    "result": preflight,
                }
                try:
                    monitor_targets = resolve_monitor_targets(preflight, selected_ids, provider=provider)
                except Exception as exc:
                    monitor_targets = []
                    monitor_target_error = (
                        "monitor target resolution failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                summary["monitoring"] = {
                    "status": summary["monitoring_status"],
                    "policy": monitor_policy(monitor_enabled, provider=provider),
                    "targets": monitor_targets,
                }
                if monitor_enabled:
                    try:
                        summary["monitoring"]["event_exchange"] = (
                            prepare_benchmark_event_exchange(result_dir)
                        )
                    except Exception as exc:
                        monitor_exchange_error = (
                            "monitor event exchange preparation failed: "
                            f"{type(exc).__name__}: {exc}"
                        )

            stage = "container-plan" if execution != "local" else "local-plan"
            case_name = request.case.split(":", 1)[0]
            host_addr = "127.0.0.1"
            case_log_dir = result_dir / case_name / f"{host_addr}_noderank0"
            case_log_dir.mkdir(parents=True, exist_ok=True)
            subprocess_env: dict[str, str] | None = None

            if execution == "docker":
                assert bindings is not None and image_info is not None
                container_name = re.sub(
                    r"[^a-zA-Z0-9_.-]+", "-", f"flagperf-{case_name}-{run_id}"
                ).lower()
                command = [
                    "docker", "run", "--rm", "--name", container_name,
                    *provider.docker_args(config, bindings),
                    f"--shm-size={config['shm_size']}",
                    "-e", "DO_NOT_TRACK=1",
                    "-e", "PYTHONDONTWRITEBYTECODE=1",
                    "-v", f"{BASE_DIR}:/workspace/FlagPerf/base:ro",
                    "-v", f"{result_dir}:/workspace/FlagPerf/results:rw",
                    "-w", "/workspace/FlagPerf/base",
                ]
                if request.allow_privileged_root:
                    command.append("--privileged")
                setup = provider.bootstrap(BASE_DIR, config)
                container_probe = provider.container_preflight(config, bindings)
                if container_probe:
                    setup += shlex.join(container_probe) + " && "
                worker_args = [
                    provider.worker_python(config), "/workspace/FlagPerf/base/benchmark_worker.py",
                    "--case-assets", "/workspace/FlagPerf/results/case-assets.json",
                    "--case_name", request.case,
                    "--nnodes", "1",
                    "--nproc_per_node", str(nproc),
                    "--node_rank", "0",
                    "--master_addr", "127.0.0.1",
                    "--master_port", str(request.master_port),
                    "--host_addr", host_addr,
                    "--vendor", provider.name,
                    "--bench_or_tool", "BENCHMARK",
                    "--perf_path", "/workspace/FlagPerf/base",
                    "--log_dir", "/workspace/FlagPerf/results",
                    "--log_level", request.log_level,
                ]
                if monitor_enabled and monitor_exchange_error is None:
                    worker_args.append("--monitor-events")
                inner = setup + "exec " + shlex.join(worker_args)
                command.extend([
                    config["image"], "/bin/bash", "-lc", inner,
                ])
                runtime_identity_resolved: dict[str, Any] = {"image_id": image_info["Id"]}
            elif execution == "container":
                assert container_info is not None and target_container_name is not None
                container_name = target_container_name
                mapped_dies = (
                    _container_mapped_ascend_dies(container_info)
                    if provider.name == "ascend" else None
                )
                visible_local = _resolve_container_visible_devices(
                    selected_ids,
                    mapped_dies,
                    privileged=bool((container_info.get("HostConfig") or {}).get("Privileged")),
                )
                mounts = container_info.get("Mounts") or []
                perf_in_container = (
                    request.perf_path_in_container
                    or _container_bind_path(BASE_DIR, mounts, require_rw=False)
                )
                if perf_in_container is None:
                    stage_root, perf_in_container = _stage_base_into_container(
                        target_container_name, run_id
                    )
                    container_cleanup_paths.append(stage_root)
                result_in_container = (
                    request.result_dir_in_container
                    or _container_bind_path(result_dir, mounts, require_rw=True)
                )
                if result_in_container is None:
                    staged_container_results = _stage_results_in_container(
                        target_container_name,
                        run_id,
                        result_dir,
                        case_name,
                        monitor_events=monitor_enabled and monitor_exchange_error is None,
                    )
                    container_cleanup_paths.append(staged_container_results)
                    result_in_container = staged_container_results
                exec_env = _non_docker_env(
                    provider.name, config, static_plan,
                    visible_devices=visible_local, nproc=nproc,
                )
                worker_args = [
                    provider.worker_python(config),
                    f"{perf_in_container}/benchmark_worker.py",
                    "--case-assets", f"{result_in_container}/case-assets.json",
                    "--case_name", request.case,
                    "--nnodes", "1",
                    "--nproc_per_node", str(nproc),
                    "--node_rank", "0",
                    "--master_addr", "127.0.0.1",
                    "--master_port", str(request.master_port),
                    "--host_addr", host_addr,
                    "--vendor", provider.name,
                    "--bench_or_tool", "BENCHMARK",
                    "--perf_path", perf_in_container,
                    "--log_dir", result_in_container,
                    "--log_level", request.log_level,
                ]
                if monitor_enabled and monitor_exchange_error is None:
                    worker_args.append("--monitor-events")
                shell_steps: list[str] = []
                if provider.name == "ascend" and request.cann_env:
                    quoted_env = shlex.quote(request.cann_env)
                    shell_steps.append(f"if [ -f {quoted_env} ]; then source {quoted_env}; fi")
                    shell_steps.append("mkdir -p /tmp/flagrt-cache/triton")
                shell_steps.append("exec " + shlex.join(worker_args))
                command = ["docker", "exec"]
                for key, value in sorted(exec_env.items()):
                    command.extend(["-e", f"{key}={value}"])
                command.extend([target_container_name, "bash", "-c", " && ".join(shell_steps)])
                runtime_identity_resolved = {
                    "execution_mode": "container",
                    "container_name": target_container_name,
                    "image_id": summary["runtime"]["image_id"],
                    "visible_devices": visible_local,
                    "staged_base": bool(
                        not request.perf_path_in_container
                        and _container_bind_path(BASE_DIR, mounts, require_rw=False) is None
                    ),
                    "staged_results": staged_container_results is not None,
                }
            else:
                container_name = f"local-{run_id}"
                visible_local = ",".join(map(str, selected_ids))
                local_env = _non_docker_env(
                    provider.name, config, static_plan,
                    visible_devices=visible_local, nproc=nproc,
                )
                subprocess_env = {**os.environ, **local_env}
                worker_args = [
                    sys.executable,
                    str(BASE_DIR / "benchmark_worker.py"),
                    "--case-assets", str(result_dir / "case-assets.json"),
                    "--case_name", request.case,
                    "--nnodes", "1",
                    "--nproc_per_node", str(nproc),
                    "--node_rank", "0",
                    "--master_addr", "127.0.0.1",
                    "--master_port", str(request.master_port),
                    "--host_addr", host_addr,
                    "--vendor", provider.name,
                    "--bench_or_tool", "BENCHMARK",
                    "--perf_path", str(BASE_DIR),
                    "--log_dir", str(result_dir),
                    "--log_level", request.log_level,
                ]
                shell_steps = []
                if provider.name == "ascend" and request.cann_env and Path(request.cann_env).is_file():
                    shell_steps.append(f"source {shlex.quote(request.cann_env)}")
                if provider.name == "ascend":
                    shell_steps.append("mkdir -p /tmp/flagrt-cache/triton")
                if shell_steps:
                    shell_steps.append("exec " + shlex.join(worker_args))
                    command = ["bash", "-c", " && ".join(shell_steps)]
                else:
                    command = worker_args
                runtime_identity_resolved = {
                    "execution_mode": "local",
                    "image_id": "externally-managed",
                    "visible_devices": visible_local,
                }

            summary["resolved_plan"] = {
                **static_plan,
                "case_config": stored_case_config,
                "runtime_identity": runtime_identity_resolved,
                "selection": selection,
                "monitor_event_exchange": summary["monitoring"].get(
                    "event_exchange"
                ),
                "nproc_per_node": nproc,
                "container_name": container_name,
                "command": command,
            }
            write_json(result_dir / "resolved-plan.json", summary["resolved_plan"])
            write_json(result_dir / "summary.json", summary)

            stage = "container-run" if execution != "local" else "local-run"
            if bindings is not None:
                lease = DeviceLease(
                    [item.legacy_logical_id for item in bindings if item.legacy_logical_id is not None],
                    resource_keys=[item.resource_key for item in bindings], run_id=run_id, kind="benchmark")
            else:
                lease = DeviceLease(selected_ids, run_id=run_id, kind="benchmark")
            lease.acquire()
            summary["device_lease"] = lease.record()
            timed_out = False
            usage_monitor = None
            if monitor_enabled:
                monitor_setup_error = monitor_target_error or monitor_exchange_error
                if monitor_setup_error is not None:
                    monitor_result = write_monitor_terminal_summary(
                        result_dir,
                        provider=provider,
                        status="failed",
                        enabled=True,
                        targets=monitor_targets,
                        reason=monitor_setup_error,
                    )
                else:
                    try:
                        usage_monitor = create_usage_monitor(monitor_targets, provider=provider)
                        usage_monitor.start()
                    except Exception as exc:
                        reasons = [
                            "monitor startup failed: "
                            f"{type(exc).__name__}: {exc}"
                        ]
                        if usage_monitor is not None:
                            try:
                                usage_monitor.stop()
                            except Exception as stop_exc:
                                reasons.append(
                                    "monitor cleanup after startup failure failed: "
                                    f"{type(stop_exc).__name__}: {stop_exc}"
                                )
                        usage_monitor = None
                        monitor_result = write_monitor_terminal_summary(
                            result_dir,
                            provider=provider,
                            status="failed",
                            enabled=True,
                            targets=monitor_targets,
                            reason="; ".join(reasons),
                        )
            else:
                monitor_result = write_monitor_terminal_summary(
                    result_dir,
                    provider=provider,
                    status="not-run",
                    enabled=False,
                    targets=monitor_targets,
                    reason=(
                        "Benchmark monitoring is skipped in --execution local; "
                        "run --execution container from host to collect host usage telemetry"
                        if execution == "local"
                        else "Benchmark monitoring disabled by --monitor off"
                    ),
                )
            container_started_at = utc_now()
            container_started_monotonic_ns = time.monotonic_ns()
            try:
                try:
                    with RunProgress("Benchmark", case=request.case) as progress:
                        proc = subprocess.run(
                            command,
                            text=True,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            check=False,
                            timeout=request.context.timeout,
                            env=subprocess_env,
                        )
                        progress.finished(proc.returncode)
                    runner_log = proc.stdout or ""
                    returncode = proc.returncode
                except subprocess.TimeoutExpired as exc:
                    timed_out = True
                    runner_log = exc.stdout or ""
                    if isinstance(runner_log, bytes):
                        runner_log = runner_log.decode(errors="replace")
                    runner_log += (
                        f"\nFlagPerf Benchmark timeout after "
                        f"{request.context.timeout}s\n"
                    )
                    if execution == "docker":
                        subprocess.run(
                            ["docker", "rm", "-f", container_name],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            check=False,
                        )
                    returncode = 124
                except KeyboardInterrupt:
                    if execution == "docker":
                        subprocess.run(
                            ["docker", "rm", "-f", container_name],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            check=False,
                        )
                    runner_log = "FlagPerf Benchmark interrupted by operator\n"
                    returncode = 130
            finally:
                container_finished_monotonic_ns = time.monotonic_ns()
                if staged_container_results is not None and target_container_name is not None:
                    _collect_staged_results(
                        target_container_name, staged_container_results, result_dir
                    )
                if container_cleanup_paths and target_container_name is not None:
                    _cleanup_container_staging(target_container_name, container_cleanup_paths)
                    container_cleanup_paths.clear()
                container_record = {
                    "schema_version": 1,
                    "kind": "container-window",
                    "case": request.case,
                    "container_name": container_name,
                    "started_at": container_started_at,
                    "finished_at": utc_now(),
                    "started_monotonic_ns": container_started_monotonic_ns,
                    "finished_monotonic_ns": container_finished_monotonic_ns,
                    "duration_s": round(
                        (
                            container_finished_monotonic_ns
                            - container_started_monotonic_ns
                        ) / 1e9,
                        9,
                    ),
                }
                if monitor_enabled:
                    monitor_result = finalize_benchmark_monitor_safely(
                        usage_monitor,
                        result_dir,
                        container_record,
                        selected_ids,
                        nproc,
                        monitor_targets,
                        monitor_result if usage_monitor is None else None,
                        provider=provider, bindings=bindings,
                    )
                summary["monitoring"] = monitor_result
                summary["monitoring_status"] = monitor_result["status"]
                try:
                    lease.release()
                finally:
                    summary["device_lease"]["released_at"] = utc_now()
            (result_dir / "runner.log").write_text(
                runner_log, encoding="utf-8", errors="replace"
            )

            stage = "result-parsing"
            benchmark_log_path = case_log_dir / "benchmark.log.txt"
            benchmark_log = (
                benchmark_log_path.read_text(encoding="utf-8", errors="replace")
                if benchmark_log_path.is_file()
                else ""
            )
            parsed = parse_benchmark_results(benchmark_log, nproc)
            parsed.update({
                "case": request.case,
                "container_returncode": returncode,
                "timed_out": timed_out,
                "fallback_count": (
                    sum(runner_log.count(marker) + benchmark_log.count(marker)
                        for marker in provider.fallback_markers)
                ),
                "benchmark_log": (
                    str(benchmark_log_path.relative_to(result_dir))
                    if benchmark_log_path.is_file() else None
                ),
            })
            if parsed["fallback_count"]:
                parsed["status"] = "failed"
                parsed["failure_reason"] = "cpu-fallback-detected"
            write_json(result_dir / "benchmark-result.json", parsed)

            execution_status = "passed" if returncode == 0 else "failed"
            measurement_status = parsed["status"]
            status = aggregate_benchmark_status(
                execution_status,
                measurement_status,
                str(summary.get("monitoring_status")),
                monitor_enabled=monitor_enabled,
            )

            stage = "host-postflight"
            if execution == "local":
                summary["host_postflight"] = {
                    "status": "not-run",
                    "reason": "local mode does not run host preflight/postflight",
                }
            else:
                try:
                    postflight_path = run_host_preflight(
                        result_dir,
                        config, request.context,
                        label="host-postflight",
                    )
                    postflight = json.loads(postflight_path.read_text(encoding="utf-8"))
                    summary["host_postflight"] = {
                        "status": "passed",
                        "path": str(postflight_path.relative_to(result_dir)),
                        "result": postflight,
                    }
                except Exception as exc:
                    summary["host_postflight"] = {
                        "status": "failed",
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                    }
                    if status == "passed":
                        status = "partial"

            summary.update({
                "status": status,
                "execution_status": execution_status,
                "measurement_status": measurement_status,
                "container_returncode": returncode,
                "timed_out": timed_out,
                "benchmark_result": "benchmark-result.json",
                "finished_at": utc_now(),
                "wall_clock_duration_s": round(
                    time.perf_counter() - wall_started, 4
                ),
            })
            write_json(result_dir / "summary.json", summary)
        except Exception as exc:
            if container_cleanup_paths and target_container_name is not None:
                _cleanup_container_staging(target_container_name, container_cleanup_paths)
            if lease is not None:
                lease.release()
            monitor_summary_path = (
                result_dir / "benchmark-monitor" / "summary.json"
            )
            if not monitor_summary_path.is_file():
                embedded_monitor = summary.get("monitoring")
                targets = (
                    embedded_monitor.get("targets", [])
                    if isinstance(embedded_monitor, dict) else []
                )
                monitor_result = write_monitor_terminal_summary(
                    result_dir,
                    provider=provider,
                    status="not-run",
                    enabled=monitor_enabled,
                    targets=targets,
                    reason=(
                        f"Benchmark failed at stage {stage} before a complete "
                        "monitor lifecycle was available"
                        if monitor_enabled
                        else (
                            "Benchmark monitoring is skipped in --execution local"
                            if execution == "local"
                            else "Benchmark monitoring disabled by --monitor off"
                        )
                    ),
                )
                summary["monitoring"] = monitor_result
                summary["monitoring_status"] = monitor_result["status"]
            summary.update({
                "status": "failed",
                "execution_status": "failed",
                "measurement_status": "not_available",
                "failure_stage": stage,
                "error": str(exc),
                "error_type": type(exc).__name__,
                "finished_at": utc_now(),
                "wall_clock_duration_s": round(
                    time.perf_counter() - wall_started, 4
                ),
            })
            result_path = result_dir / "benchmark-result.json"
            if not result_path.is_file():
                write_json(result_path, {
                    "schema_version": 1,
                    "status": "failed",
                    "case": request.case,
                    "failure_stage": stage,
                    "error": str(exc),
                    "metrics": [],
                })
            write_json(result_dir / "summary.json", summary)
            try:
                generate_benchmark_report(result_dir)
            except Exception as report_exc:
                summary["report_generation"] = {
                    "schema_version": BENCHMARK_REPORT_SCHEMA_VERSION,
                    "status": "failed",
                    "error": str(report_exc),
                    "error_type": type(report_exc).__name__,
                }
                write_json(result_dir / "summary.json", summary)
            print(f"ERROR: {exc}", file=sys.stderr)
            print(f"Result directory: {result_dir}")
            return 1

        try:
            generate_benchmark_report(result_dir)
        except Exception as exc:
            current = json.loads(
                (result_dir / "summary.json").read_text(encoding="utf-8")
            )
            current["report_generation"] = {
                "schema_version": BENCHMARK_REPORT_SCHEMA_VERSION,
                "status": "failed",
                "error": str(exc),
                "error_type": type(exc).__name__,
            }
            write_json(result_dir / "summary.json", current)
            print(f"WARNING: Benchmark report generation failed: {exc}", file=sys.stderr)

        print(f"Result directory: {result_dir}")
        if summary["status"] == "passed":
            return 0
        if summary["status"] == "partial":
            return 2
        return 1
