# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Cambricon MLU590 Toolkit host lifecycle: locked image, selected nodes, leases and evidence."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import time
import uuid

from executors.common import (BASE_DIR, ConfigurationError, DeviceLease, load_host_config,
                              runtime_lock_record, validate_runtime_identity)
from executors.lifecycle import HostCommands, ManagedContainer
from base.vendors.registry import get_provider
from toolkits._common.cambricon.MLU590.contract import (CASES, SMOKE, case_points, contract_record,
                                                   layer_status, validate_selection, target_name,
                                                   point_metrics, samples_for, validate_sample_record,
                                                   PAYLOAD_MIB_RANGE, P2P_BYTES_RANGE,
                                                   MATRIX_SIZE_RANGE, COMPUTE_SAMPLES_RANGE,
                                                   TRANSFER_SAMPLES_RANGE, LATENCY_SAMPLES_RANGE,
                                                   P2P_SAMPLES_RANGE)
from toolkits._common.cambricon.MLU590.evidence import index, now, sha256, write_json

# Shared flag names (--allow-candidate-runtime, --privilege-command, --repeat,
# --warmup, --matrix-size, --command-timeout, --smoke, --payload-mib,
# --p2p-bytes, --compute-samples, --transfer-samples, --p2p-samples) are
# registered once by the P800/PPU executors on the same parser; their
# registered defaults are the single source of truth and Cambricon defaults stay
# aligned with them. Only --latency-samples is vendor-specific (registered by
# this module).
DEFAULTS = {"allow_candidate_runtime": False, "privilege_command": "", "repeat": 5,
            "payload_mib": 512, "p2p_bytes": 40000000, "matrix_size": 8192,
            "compute_samples": 50, "transfer_samples": 25, "latency_samples": 50,
            "p2p_samples": 15, "warmup": 5, "command_timeout": 600,
            "compute_timeout": 900, "smoke": False}

# P800-only options: inert for the Cambricon runtime, so an explicitly changed
# value must be rejected instead of silently ignored. PPU-only keys reuse the
# same shared names, so no separate list is needed for them here.
P800_ONLY_OPTIONS = ("allow_busy_devices", "samples", "payload_bytes", "p2p_payload_bytes",
                     "pinned_api", "async_chunk_bytes")


def add_cli_arguments(parser):
    # Shared flags (--allow-candidate-runtime, --privilege-command, --repeat,
    # --minimum-seconds, --smoke) are defined by the p800 vendor arguments and
    # gathered via getattr with these DEFAULTS as fallbacks.
    parser.add_argument("--latency-samples", type=int, default=50,
                        help="Cambricon per-size copy-latency samples per point")


def settings_for(request):
    options = {**DEFAULTS, **(getattr(request, 'cambricon_options', None) or {})}
    options["minimum_seconds"] = float((getattr(request, "p800_options", None) or {}).get("minimum_seconds") or 0.0)
    if options["smoke"]:
        options.update({**SMOKE, "minimum_seconds": 0.0})
    return options


def plan(request, config_path, config):
    if request.context.physical_device_ids is None:
        raise ConfigurationError("Cambricon Toolkit requires explicit --physical-device-ids; legacy aliases are ambiguous")
    ids = request.context.selection_request()["requested_ids"]
    try:
        validate_selection(ids)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
    if not set(ids).issubset(config["expected_device_ids"]):
        raise ConfigurationError("physical selection is outside the locked inventory")
    cases = list(request.cases or CASES)
    if len(cases) != len(set(cases)) or set(cases)-set(CASES):
        raise ConfigurationError("select unique registered Cambricon Toolkit cases")
    if request.legacy_probe or request.allow_privileged_root or request.allow_disruptive_dmi:
        raise ConfigurationError("Ascend legacy/privileged/DMI flags do not apply to Cambricon Toolkit")
    if request.latency_sizes is not None or request.hccl_min_bytes != "8K" or request.hccl_max_bytes != "1G":
        raise ConfigurationError("Cambricon uses library-child latency semantics; Ascend HCCL options do not apply")
    from executors.p800_toolkit import DEFAULTS as P800_DEFAULTS
    changed_p800_only = [key for key in P800_ONLY_OPTIONS
                         if (request.p800_options or {}).get(key, P800_DEFAULTS[key]) != P800_DEFAULTS[key]]
    if changed_p800_only:
        raise ConfigurationError("P800-only options do not apply to Cambricon Toolkit: " + ", ".join(sorted(changed_p800_only)))
    options = settings_for(request)
    if not (1 <= options["repeat"] <= 20 and 0 <= options["warmup"] <= 100
            and PAYLOAD_MIB_RANGE[0] <= options["payload_mib"] <= PAYLOAD_MIB_RANGE[1]
            and MATRIX_SIZE_RANGE[0] <= options["matrix_size"] <= MATRIX_SIZE_RANGE[1] and options["matrix_size"] % 8 == 0
            and COMPUTE_SAMPLES_RANGE[0] <= options["compute_samples"] <= COMPUTE_SAMPLES_RANGE[1]
            and TRANSFER_SAMPLES_RANGE[0] <= options["transfer_samples"] <= TRANSFER_SAMPLES_RANGE[1]
            and LATENCY_SAMPLES_RANGE[0] <= options["latency_samples"] <= LATENCY_SAMPLES_RANGE[1]
            and P2P_SAMPLES_RANGE[0] <= options["p2p_samples"] <= P2P_SAMPLES_RANGE[1]
            and P2P_BYTES_RANGE[0] <= options["p2p_bytes"] <= P2P_BYTES_RANGE[1]
            and 0 <= options["minimum_seconds"] <= 120 and options["command_timeout"] > options["minimum_seconds"]
            and 5 <= options["command_timeout"] <= 1800 and 30 <= options["compute_timeout"] <= 3600):
        raise ConfigurationError("invalid or unbounded Cambricon workload settings")
    try:
        HostCommands(options["privilege_command"])
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
    return {"schema_version": 1, "kind": "toolkit", "suite": "cambricon-mlu-toolkit", "vendor": "cambricon", "chip": "MLU590",
            "mode": "static-dry-run" if request.context.dry_run else "execution", "host_config": str(config_path),
            "cases": cases, "settings": options, "selection_request": request.context.selection_request(),
            "excluded_capabilities": sorted(contract_record(options)["excluded_capabilities"]),
            "runtime_lock": runtime_lock_record(config.get("runtime_profile"), vendor="cambricon"),
            "permissions": {"network": "none", "privileged_root": False, "ipc_namespace": "private", "pid_namespace": "private",
                            "read_only_root": True, "cap_drop": ["ALL"],
                            "foreign_handles": "not permitted; idle cards only, regardless of Base sharing settings"},
            "monitoring": {"compute": request.compute_monitor, "data_movement": request.data_movement_monitor, "required_samples": 10},
            "logical_point_counts": {c: len(case_points(c, ids, options["payload_mib"], options["p2p_bytes"])) for c in cases},
            "repeat_count": options["repeat"],
            "point_counts": {c: len(case_points(c, ids, options["payload_mib"], options["p2p_bytes"])) * options["repeat"] for c in cases},
            "source": "isolated ctypes children over libcnrt + torch.mlu identity capacity; no Base workload reuse",
            "identity_gate": "host cnmon UUID -> selected nodes only -> child torch.mlu identity driver-order UUID readback (uuid-only; libcnrt 7.7.x has no PCI query)",
            "stages": ["image-identity", "preflight", "lease", "locked-preflight", "container-inspect", "library-child-run", "monitor-finalize", "cleanup", "postflight", "lease-release", "report", "hash-index"]}


def inspect(config, selected, commands, directory):
    """Toolkit always requires exclusive, healthy cards (reviewer fix mirrored)."""
    return get_provider("cambricon").inspect_host(config, selected, commands, directory, allow_shared=False)


def container_spec(root, host, image):
    from base.vendors.cambricon.recovery import labels
    mounts = [(str(BASE_DIR), "/workspace/FlagPerf/base", False),
              (str(root / "control"), "/run/flagperf", False),
              (str(root / "toolkit-evidence"), "/workspace/FlagPerf/results/toolkit-evidence", True)]
    devices = [(d["host_device_node"], d["container_node"], "rwm") for d in host["devices"]]
    # /dev/cambricon_ctl is the driver management node required by the vendor stack.
    devices += [("/dev/cambricon_ctl", "/dev/cambricon_ctl", "rwm")]
    args = labels(host) + ["--network=none", "--ipc=private", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
            "--pids-limit=512", "--shm-size=256m", "--tmpfs", "/tmp:rw,nosuid,size=1g",
            # cap-drop ALL removes DAC_OVERRIDE, so container root needs the host
            # user's group to write the group-writable toolkit-evidence mount
            # (same contract as the bounded-probe container).
            "--group-add", str(os.getgid()),
            "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "PYTHONNOUSERSITE=1"]
    for source, target, permissions in devices:
        args += ["--device", source+":"+target+":"+permissions]
    for source, target, writable in mounts:
        args += ["--mount", f"type=bind,src={source},dst={target}" + ("" if writable else ",readonly")]
    args += ["--entrypoint", "/bin/bash", image, "/workspace/FlagPerf/base/toolkits/_common/cambricon/MLU590/bootstrap.sh"]
    return args, {"image_id": image, "devices": devices, "mounts": mounts, "network": "none"}


def validate_manifest(root, manifest, summary):
    """Reconcile the completed runner plan before trusting any target path or result."""
    static = summary["resolved_plan"]
    settings = static["settings"]
    ids = static["selection_request"]["requested_ids"]
    context = root / "control/host-context.json"
    if (manifest.get("schema_version") != 1 or manifest.get("suite") != "cambricon-mlu-toolkit"
            or manifest.get("run_id") != summary["run_id"] or manifest.get("context_sha256") != sha256(context)
            or not manifest.get("finished_at") or manifest.get("settings") != settings
            or manifest.get("selected_physical_device_ids") != ids
            or set(manifest["cases"]) != set(static["cases"])):
        raise ValueError("incomplete or mismatched Cambricon runner manifest")
    host = json.loads(context.read_text())["host"]
    slots = [dict(d, local_index=i) for i, d in enumerate(
        sorted(host["devices"], key=lambda d: d["host_physical_id"]))]
    bindings = {d["host_physical_id"]: d for d in slots}
    for name, case in manifest["cases"].items():
        points = case_points(name, ids, settings["payload_mib"], settings["p2p_bytes"])
        expected = [(target_name(p, r), p, r) for p in points for r in range(1, settings["repeat"] + 1)]
        targets = case["targets"]
        if not points or "setup_error" in manifest:
            expected = [("unavailable", None, None)]
            status = "failed" if "setup_error" in manifest else "not-run"
            if targets[0]["measurement_status"] != status:
                raise ValueError("invalid unavailable point status")
        elif len(expected) != static["point_counts"][name]:
            raise ValueError("resolved point count changed")
        if [(t["target"], t.get("point"), t.get("repetition")) for t in targets] != expected:
            raise ValueError("incomplete or mismatched point coverage: " + name)
        for t in targets:
            if t["measurement_status"] != "passed":
                if t["metrics"] or (t.get("point") is not None and t["measurement_status"] != "failed"):
                    raise ValueError("invalid unmeasured point")
                continue
            point, rep = t["point"], t["repetition"]
            directory = root / "toolkit-evidence/cases" / name / t["target"]
            child = json.loads((directory / "child-record.json").read_text())
            count = samples_for(name, point, settings)[0]
            validate_sample_record(child, point, count, slots=slots, visible_slots=slots,
                                   case=name, minimum_seconds=settings["minimum_seconds"])
            expected_bindings = [bindings[point[k]] for k in ("source", "destination") if k in point]
            window = {"started_monotonic_s": child["started_monotonic_ns"] / 1e9,
                      "finished_monotonic_s": child["finished_monotonic_ns"] / 1e9,
                      "role": "capacity-query" if point["mode"] == "capacity-query" else "measurement"}
            if (child["repetition"] != rep or child["repeat_count"] != settings["repeat"]
                    or json.loads((directory / "samples.json").read_text()) != {"samples_ns": child["samples_ns"]}
                    or t["bindings"] != expected_bindings or t["measurement_window"] != window
                    or t["tool_record"] != {k: v for k, v in child.items() if k != "samples_ns"}
                    or t["metrics"] != point_metrics(child, name, point, rep, settings, directory, root / "toolkit-evidence")
                    or len(t["commands"]) != 1 or t["commands"][0]["returncode"] != 0):
                raise ValueError("point evidence differs from measured record: " + t["target"])
        if (case["measurement_status"] != layer_status(t["measurement_status"] for t in targets)
                or case["metrics"] != [m for t in targets for m in t["metrics"]]):
            raise ValueError("inconsistent case result: " + name)
    measured = layer_status(c["measurement_status"] for c in manifest["cases"].values())
    expected_exit = 1 if measured == "failed" else 2  # host diagnosis and monitoring still pending
    if (manifest["measurement_status"] != measured or summary.get("container_exit_code") != expected_exit
            or manifest["status"] != ("failed" if measured == "failed" else "partial")):
        raise ValueError("runner exit code and final measurement status disagree")


def finalize_monitor(root, manifest, monitor, request, *, host_ok):
    windows = []
    for case in manifest["cases"].values():
        for target in case["targets"]:
            if "measurement_window" in target and monitor is not None:
                win = target["measurement_window"]
                for binding in target["bindings"]:
                    windows.append({"device_id": "cambricon/"+binding["uuid"], "role": "measurement",
                                    "started_offset_s": win["started_monotonic_s"]-monitor.origin_monotonic_s,
                                    "finished_offset_s": win["finished_monotonic_s"]-monitor.origin_monotonic_s})
    if monitor is not None:
        monitor.finish(root, root / "toolkit-evidence/monitor", windows, [], min_samples_per_target=10,
                       window_semantics="sample loops include resets and verification, excluding startup, allocation and warmup")
    for name, case in manifest["cases"].items():
        enabled = (request.compute_monitor if name.startswith("computation-") else request.data_movement_monitor) == "on"
        for target in case["targets"]:
            status, counts = "not-run", {}
            health_fault = False
            if target.get("measurement_status") == "passed" and monitor is not None and enabled:
                win = target["measurement_window"]
                invalid = 0
                for binding in target["bindings"]:
                    matching = [s for s in monitor.samples if s.get("device_id") == "cambricon/"+binding["uuid"]
                                and s["started_offset_s"]+monitor.origin_monotonic_s >= win["started_monotonic_s"]
                                and s["finished_offset_s"]+monitor.origin_monotonic_s <= win["finished_monotonic_s"]]
                    health_fault |= any(s.get("health_fault") and s["device_id"] == "cambricon/"+binding["uuid"]
                                        and s["started_offset_s"]+monitor.origin_monotonic_s <= win["finished_monotonic_s"]
                                        and s["finished_offset_s"]+monitor.origin_monotonic_s >= win["started_monotonic_s"]
                                        for s in monitor.samples)
                    counts[str(binding["host_physical_id"])] = sum(s["valid"] for s in matching)
                    invalid += sum(not s["valid"] for s in matching)
                if win["role"] == "capacity-query":
                    # Capacity is a static query; its own raw query is its observation.
                    status = "passed"
                    target["monitor_scope"] = "static capacity/health query, no concurrent-load requirement"
                else:
                    status = "passed" if counts and min(counts.values()) >= 10 and not invalid else "partial"
                target["monitor_sample_counts"] = counts
                target["invalid_monitor_samples"] = invalid
            if health_fault:
                status = "failed"
                target["error"] = "cnmon reported a device or driver health fault during measurement"
            target["monitoring_status"] = status
            if not host_ok or health_fault or target["measurement_status"] == "failed":
                target["diagnosis_status"] = "failed"
            elif target["measurement_status"] == "passed":
                target["diagnosis_status"] = "passed"
            if target.get("status") != "resource-blocked":
                target["status"] = compose_status(target["measurement_status"], status, target.get("diagnosis_status", "not-run"))
            write_json(root / "toolkit-evidence/cases" / name / target["target"] / "metrics.json", target)
        case["diagnosis_status"] = layer_status(t["diagnosis_status"] for t in case["targets"])
        case["monitoring_status"] = layer_status(t["monitoring_status"] for t in case["targets"])
        case["status"] = compose_status(case.get("measurement_status", "not-run"), case["monitoring_status"], case.get("diagnosis_status", "not-run"))
        write_json(root / "toolkit-evidence/cases" / name / "metrics.json", case)
    manifest["monitoring_status"] = layer_status(c["monitoring_status"] for c in manifest["cases"].values())
    manifest["diagnosis_status"] = layer_status(c.get("diagnosis_status", "not-run") for c in manifest["cases"].values())
    manifest["status"] = compose_status(manifest.get("measurement_status", "not-run"), manifest["monitoring_status"], manifest["diagnosis_status"])


def compose_status(measurement, monitoring, diagnosis):
    if "failed" in (measurement, monitoring, diagnosis):
        return "failed"
    if (measurement, monitoring, diagnosis) == ("passed", "passed", "passed"):
        return "passed"
    return "partial"


def finalize_evidence(root, summary, monitor, request):
    directory = root / "toolkit-evidence"
    manifest_path = directory / "manifest.json"
    coverage_path = directory / "diagnostics/coverage.json"
    coverage = json.loads(coverage_path.read_text()) if coverage_path.is_file() else {}
    host_ok = (summary["status"] != "failed" and summary.get("postflight_status") == "passed"
               and summary.get("lease_released") is True)
    try:
        manifest = json.loads(manifest_path.read_text())
        validate_manifest(root, manifest, summary)
        finalize_monitor(root, manifest, monitor, request, host_ok=host_ok)
    except Exception as exc:
        # Keep interrupted or untrusted child output separate. Do not construct
        # any filesystem paths from it, or publish its partial metric list.
        if manifest_path.exists():
            manifest_path.rename(directory / "manifest.incomplete.json")
        summary.setdefault("failure_stage", "evidence-finalization")
        summary.setdefault("error", str(exc))
        summary["evidence_error"] = str(exc)
        failed = {"status": "failed", "measurement_status": "failed" if "container_exit_code" in summary else "not-run",
                  "monitoring_status": "not-run", "diagnosis_status": "failed"}
        manifest = {"schema_version": 1, "suite": "cambricon-mlu-toolkit", "run_id": summary["run_id"], **failed,
                    "cases": {c: {**failed, "metrics": [], "targets": [], "commands": [], "error": summary["error"]}
                              for c in summary["resolved_plan"]["cases"]}}
    summary.update({k: manifest[k] for k in ("status", "measurement_status", "monitoring_status", "diagnosis_status")})
    coverage.update(status=manifest["diagnosis_status"], postflight_status=summary.get("postflight_status", "not-run"),
                    cases={k: v["diagnosis_status"] for k, v in manifest["cases"].items()})
    write_json(coverage_path, coverage)
    write_json(manifest_path, manifest)
    summary["toolkit_evidence"] = {"path": "toolkit-evidence/manifest.json", "status": manifest["status"]}


def execute(request, static):
    _, config = load_host_config(request.context.config)
    options = static["settings"]
    if static["runtime_lock"]["image_manifest"]["validated"] is not True and not options["allow_candidate_runtime"]:
        raise ConfigurationError("Cambricon candidate requires --allow-candidate-runtime")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    root = request.context.resolved_result_root(config) / run_id
    root.mkdir(parents=True, exist_ok=False)
    for name in ("control", "toolkit-evidence"):
        (root / name).mkdir()
    # Container root (with the host group added) writes evidence here while the
    # non-privileged host executor keeps enriching it after the run.
    os.chmod(root / "toolkit-evidence", 0o770)
    summary = {"schema_version": 1, "kind": "toolkit", "suite": "cambricon-mlu-toolkit", "vendor": "cambricon", "chip": "MLU590",
               "run_id": run_id, "status": "running", "measurement_status": "not-run", "monitoring_status": "not-run",
               "diagnosis_status": "not-run", "started_at": now(), "resolved_plan": static,
               "qualification_status": "not-qualified", "lease_released": False}
    write_json(root / "summary.json", summary)
    write_json(root / "resolved-plan.json", static)
    commands = HostCommands(options["privilege_command"], deadline=time.monotonic()+request.context.timeout+180)
    container = ManagedContainer(commands, root, "flagperf-toolkit-"+run_id.lower(), run_id)
    selected = static["selection_request"]["requested_ids"]
    provider = get_provider("cambricon")
    lease = monitor = host = None
    stage = "image-identity"
    previous = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise KeyboardInterrupt("termination requested")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        image = static["runtime_lock"]["image_manifest"]["image_id"]
        image_result = commands.checked(["docker", "image", "inspect", image], privileged=True, evidence=root / "image-inspect.json")
        records = json.loads(image_result["stdout"])
        if len(records) != 1:
            raise RuntimeError("image identity is ambiguous")
        identity = {k: records[0].get(k) for k in ("Id", "RepoDigests", "Architecture", "Created")}
        validate_runtime_identity(config, identity, allow_candidate=options["allow_candidate_runtime"])
        provider.validate_image(json.loads(Path(static["runtime_lock"]["image_manifest"]["path"]).read_text()), identity)
        write_json(root / "image-identity.json", identity)
        stage = "host-preflight"
        host = inspect(config, selected, commands, root / "host-preflight" / socket.gethostname())
        summary["selection"] = host
        stage = "lease"
        lease = DeviceLease([], run_id=run_id, kind="toolkit", **provider.lease_spec(host))
        lease.acquire()
        write_json(root / "lease.json", lease.record())
        stage = "locked-preflight"
        locked = inspect(config, selected, commands, root / "locked-preflight")
        provider.check_identity(host, locked)
        context = {"schema_version": 1, "run_id": run_id, "host": locked, "image_identity": identity,
                   "runtime_lock": static["runtime_lock"], "cases": static["cases"], "settings": options}
        write_json(root / "control/host-context.json", context)
        source_paths = [BASE_DIR / f for f in ("run.py", "generate_toolkit_report.py", "vendors/registry.py")]
        source_paths += [BASE_DIR / "executors" / f for f in ("cambricon_toolkit.py", "toolkit.py", "lifecycle.py", "common.py")]
        source_paths += [p for directory in ("toolkits/_common/cambricon/MLU590", "vendors/cambricon", "monitoring")
                         for p in (BASE_DIR / directory).rglob("*")
                         if p.suffix in (".py", ".sh", ".json", ".yaml") and "evidence" not in p.parts and "__pycache__" not in p.parts]
        source_paths += [BASE_DIR / "toolkits" / c / "cambricon/MLU590/main.sh" for c in static["cases"]]
        source_paths = sorted(set(source_paths))
        config_snapshot = root / "code-source/host-config.json"
        config_snapshot.parent.mkdir(parents=True, exist_ok=True)
        config_snapshot.write_bytes(Path(static["host_config"]).read_bytes())
        for p in source_paths:
            if p.is_file():
                destination = root / "code-source" / p.relative_to(BASE_DIR)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(p.read_bytes())
        write_json(root / "code-identity.json", {"git_head": commands.checked(["git", "-C", str(BASE_DIR.parent), "rev-parse", "HEAD"])["stdout"].strip(),
                   "git_diff": commands.checked(["git", "-C", str(BASE_DIR.parent), "diff", "--", "base/executors", "base/toolkits", "base/generate_toolkit_report.py"])["stdout"],
                   "sources": {p.relative_to(BASE_DIR).as_posix(): sha256(p) for p in source_paths if p.is_file()},
                   "context_sha256": sha256(root / "control/host-context.json"), "host_config_sha256": sha256(config_snapshot)})
        topology = commands.run(["/usr/bin/cnmon", "info"], privileged=True,
                                evidence=root / "toolkit-evidence/topology/host-topology.txt")
        write_json(root / "toolkit-evidence/health/pre.json", host)
        write_json(root / "toolkit-evidence/diagnostics/coverage.json", {
                   "status": "pending-host-finalization",
                   "semantics": ("Cambricon diagnosis layer = toolchain compliance validation: measure child "
                                 "UUID identity join per point, full-payload memcmp for transfers and "
                                 "P2P, contract coverage validation, and cnmon "
                                 "pre/post health observation"),
                   "vendor_threshold_diagnosis": {"status": "not-available",
                                                  "reason": "no ascend-dmi equivalent threshold (aiflops/bandwidth/hbm/signalQuality) tool in this toolchain"},
                   "available_observations": ["cnmon pre/post UUID/PCI", "N/A telemetry gate", "temperature", "power", "capacity", "topology"]})
        stage = "container-inspect"
        args, expected = container_spec(root, locked, image)
        write_json(root / "container-plan.json", {"arguments": args, "expected": expected})
        container.create(args, expected)
        if request.compute_monitor == "on" or request.data_movement_monitor == "on":
            monitor = provider.create_monitor(provider.monitor_targets(host))
            monitor.interval_s = 0.5
            monitor.start()
        stage = "library-child-run"
        container.start()
        summary["container_exit_code"] = container.wait(time.monotonic()+request.context.timeout)
        if summary["container_exit_code"] not in (0, 1, 2):
            raise RuntimeError("library-child runner exited unexpectedly: " + str(summary["container_exit_code"]))
    except (Exception, KeyboardInterrupt) as exc:
        summary.update(status="failed", failure_stage=stage, error=str(exc), error_type=type(exc).__name__)
    finally:
        commands.deadline = time.monotonic()+90
        if monitor is not None:
            try:
                monitor.stop()
            except Exception as exc:
                summary["monitor_error"] = str(exc)
                summary["status"] = "failed"
        cleanup = container.cleanup()
        write_json(root / "cleanup.json", cleanup)
        summary["cleanup_status"] = cleanup["status"]
        if cleanup["container_absent"] is not True:
            summary.update(status="failed", recovery_required=True)
        if host is not None and cleanup["container_absent"] is True:
            try:
                post = inspect(config, selected, commands, root / "host-postflight")
                provider.check_identity(host, post)
                write_json(root / "toolkit-evidence/health/post.json", post)
                summary["postflight_status"] = "passed"
            except Exception as exc:
                summary.update(status="failed", postflight_status="failed", postflight_error=str(exc))
        if lease is not None:
            lease.release()
            summary["lease_released"] = True
        signal.signal(signal.SIGTERM, previous)
    finalize_evidence(root, summary, monitor, request)
    summary.update(finished_at=now(),
                   qualification_status="exploratory" if host and host.get("foreign_occupancy_observed") else "not-qualified",
                   **{key: static["runtime_lock"]["image_manifest"].get(key) for key in
                      ("release_stage", "validated", "validation_status", "validation_scope")})
    write_json(root / "summary.json", summary)
    from toolkits._common.cambricon.MLU590.report import generate
    try:
        summary["report_generation"] = generate(root)
    except Exception as exc:
        summary["status"] = "failed"
        summary["report_generation"] = {"status": "failed", "error": str(exc)}
    write_json(root / "summary.json", summary)
    index(root)
    print("Result directory:", root)
    if summary["status"] == "passed":
        return 0
    return 1 if summary["status"] == "failed" else 2
