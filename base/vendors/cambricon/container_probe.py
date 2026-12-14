# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Bounded Cambricon identity/tensor probe. Site hooks run only after host gates."""
import argparse
from datetime import datetime, timezone
import hashlib
import faulthandler
import json
import os
from pathlib import Path
import platform
import stat
import sys
import subprocess
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from base.vendors.cambricon import runtime
from base.vendors.cambricon.provider import (CONTROL_NODE, GDR_NODE, PERFORMANCE_CASES, binding_records,
                                             validate_device_set, validate_uuid)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def validate_context(context, environ, nodes, now=None):
    require(context.get("schema_version") == 1 and context.get("kind") in ("benchmark-preflight", "benchmark"),
            "invalid host context")
    require(context.get("vendor") == "cambricon", "host context is not a Cambricon run")
    benchmark = context["kind"] == "benchmark"
    require(context.get("probe_mode") in (("performance",) if benchmark else ("identity",)),
            "invalid probe mode for the Cambricon contract")
    manifest = json.loads((runtime.PROFILE / "image-manifest.json").read_text())
    runtime.validate_manifest(manifest)
    if manifest["validated"] is not True:
        require(context.get("allow_candidate_runtime") is True, "candidate runtime needs explicit authorization")
    require(isinstance(context.get("run_id"), str) and context["run_id"], "missing run identity")
    require(type(context.get("timeout")) is int and 30 <= context["timeout"] <= (600 if benchmark else 180),
            "invalid probe timeout")
    if benchmark:
        require(context.get("case") in PERFORMANCE_CASES, "unqualified performance scope")
        require(isinstance(context.get("case_assets_sha256"), str) and len(context["case_assets_sha256"]) == 64,
                "missing case asset identity")
    require(context.get("reservation_reference"), "reservation reference required")
    start = datetime.fromisoformat(context["reservation_start"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(context["reservation_end"].replace("Z", "+00:00"))
    require(start.tzinfo and end.tzinfo, "reservation timezone required")
    require(start <= (now or datetime.now(timezone.utc)) < end, "outside reservation")
    devices = context["host"]["devices"]
    validate_device_set(devices)
    require(len(devices) == context.get("nproc_per_node", 1), "device count differs from process scope")
    require(set(nodes) == {d["container_node"] for d in devices} | {CONTROL_NODE, GDR_NODE},
            "unexpected device nodes")
    require(environ.get("CUDA_VISIBLE_DEVICES") is None, "unqualified foreign vendor environment")
    return devices


def check_node_identities(devices):
    for device in devices:
        info = Path(device["container_node"]).lstat()
        require(stat.S_ISCHR(info.st_mode) and os.minor(info.st_rdev) == device["device_minor"] and
                os.major(info.st_rdev) == device["device_major"], "node major/minor mismatch")
    require(stat.S_ISCHR(Path(CONTROL_NODE).lstat().st_mode), "control node is not a character device")
    require(stat.S_ISCHR(Path(GDR_NODE).lstat().st_mode), "GDR node is not a character device")


def mlu_uuid_records(expected_count):
    """torch.mlu UUID readback over exactly the mounted card set, in driver order.

    get_device_properties(N).uuid is the framework UUID property (day-1 probe:
    it equals the cnmon UUID of host card N, including allocation attribution).
    """
    import torch
    import torch_mlu  # noqa: F401  (registers the MLU PrivateUse1 backend)
    count = torch.mlu.device_count()
    require(count == expected_count, "torch.mlu device count differs from the mounted card set")
    records = []
    for index in range(count):
        properties = torch.mlu.get_device_properties(index)
        uuid = validate_uuid(properties.uuid)
        records.append({"index": index, "uuid": uuid, "name": str(properties.name)})
    require(len({r["uuid"] for r in records}) == len(records), "torch.mlu returned duplicate UUIDs")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output
    result = {"schema_version": 1, "status": "failed", "started_monotonic_ns": time.monotonic_ns()}
    try:
        require(sys.flags.no_site, "probe must start with Python -S")
        raw = args.context.read_bytes()
        context = json.loads(raw)
        context_hash = hashlib.sha256(raw).hexdigest()
        result.update(run_id=context["run_id"], context_sha256=context_hash)
        devices = validate_context(context, os.environ, [str(p) for p in Path("/dev").glob("cambricon_dev*")
                                                         if stat.S_ISCHR(p.lstat().st_mode)] + (
                                     [CONTROL_NODE] if stat.S_ISCHR(Path(CONTROL_NODE).lstat().st_mode) else []) + (
                                     [GDR_NODE] if stat.S_ISCHR(Path(GDR_NODE).lstat().st_mode) else []))
        check_node_identities(devices)
        manifest = json.loads((runtime.PROFILE / "image-manifest.json").read_text())
        runtime.validate_manifest(manifest, context["image_identity"])
        if context.get("kind") == "benchmark":
            require(hashlib.sha256((args.context.parent / "case-assets.json").read_bytes()).hexdigest()
                    == context["case_assets_sha256"], "case asset contract changed")
        if not args.worker:
            # Keep accelerator initialization out of PID 1, as in the Biren probe.
            worker = subprocess.run([sys.executable, "-S", str(Path(__file__).resolve()),
                                     "--context", str(args.context), "--output", str(output), "--worker"],
                                    timeout=context["timeout"] + 5, check=False)
            return worker.returncode
        # Only after all side-effect-free checks may executable .pth hooks run.
        import site
        site.main()
        import torch
        lock = runtime.load_lock()
        require(platform.python_version() == lock["python"], "Python version drift")
        require(torch.__version__.split("+")[0] == lock["packages"]["torch"], "torch version drift")
        require(torch.mlu.is_available(), "MLU backend unavailable")
        require(torch.mlu.device_count() == len(devices), "visible device count differs from selection")
        records = mlu_uuid_records(len(devices))
        observed = [record["uuid"] for record in records]
        bindings = binding_records(devices, observed)  # reject whole set before any allocation
        require([binding["host_physical_id"] for binding in bindings] == sorted(
            binding["host_physical_id"] for binding in bindings),
            "torch.mlu enumeration order does not ascend with the card index")
        import importlib.metadata as metadata
        try:
            installed_mlu = metadata.version("torch_mlu")
        except metadata.PackageNotFoundError:
            installed_mlu = None
        require(installed_mlu and installed_mlu.split("+")[0] == lock["packages"]["torch-mlu"],
                "torch_mlu version drift")
        bindings_record = {"schema_version": 1, "run_id": context["run_id"], "context_sha256": context_hash,
                           "observed_uuids": observed, "bindings": bindings}
        save(output / "runtime-bindings.json", bindings_record)
        binding = bindings[0]
        index = binding["framework_logical_id"]
        faulthandler.dump_traceback_later(40, repeat=True)
        print("checkpoint: UUID set verified; selecting device", flush=True)
        device = torch.device(binding["framework_device_name"])
        print("checkpoint: creating four-element tensor", flush=True)
        tensor = torch.ones(4, device=device)
        print("checkpoint: synchronizing device", flush=True)
        torch.mlu.synchronize()
        require(str(tensor.device).startswith("mlu:") and tensor.cpu().tolist() == [1.0] * 4,
                "wrong device or tensor readback")
        print("checkpoint: tensor readback passed", flush=True)
        del tensor
        torch.mlu.empty_cache()
        torch.mlu.synchronize()
        faulthandler.cancel_dump_traceback_later()
        libraries = []
        for line in Path("/proc/self/maps").read_text().splitlines():
            parts = line.split(maxsplit=5)
            if len(parts) == 6 and parts[5].startswith("/") and ".so" in parts[5] and any(
                    token in parts[5].lower() for token in ("cambricon", "cnrt", "cnnl", "cncl", "mlu")):
                libraries.append(parts[5])
        result.update(status="passed", pid=os.getpid(), local_rank=0, binding=binding,
                      torch_version=torch.__version__, device_name=torch.mlu.get_device_properties(index).name,
                      tensor_readback=[1.0] * 4, loaded_cambricon_libraries=sorted(set(libraries)),
                      scope="identity and four-element native tensor; no performance/fallback claim")
        observation = {"schema_version": 1, "kind": "probe-observation", "run_id": context["run_id"],
                       "device_id": binding["resource_key"], "started_monotonic_ns": time.monotonic_ns()}
        save(output / "probe.json", result)
        if context.get("kind") == "benchmark":
            from base.benchmark_worker import run_bound_case
            code = run_bound_case(context, args.context, output)
            result["finished_monotonic_ns"] = time.monotonic_ns()
            result["worker_exit_code"] = code
            save(output / "probe.json", result)
            return code
        save(output / "probe-observation.json", observation)
        time.sleep(16)
        observation["finished_monotonic_ns"] = time.monotonic_ns()
        save(output / "probe-observation.json", observation)
    except Exception as exc:
        result.update(status="failed", error=str(exc), error_type=type(exc).__name__)
    result["finished_monotonic_ns"] = time.monotonic_ns()
    save(output / "probe.json", result)
    print(json.dumps(result))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
