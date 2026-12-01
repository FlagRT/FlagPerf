# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Bounded Biren identity/tensor probe. Site hooks run only after host gates."""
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
from base.vendors.biren import runtime
from base.vendors.biren.provider import CONTROL_NODE, binding_records, validate_device_set

# Performance scopes are registered together with their case contracts; keep
# this tuple identical to base/vendors/biren/provider.PERFORMANCE_CASES.
PERFORMANCE_CASES = ('computation-FP32:BR166', 'computation-BF16:BR166')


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
    require(context.get("vendor") == "biren", "host context is not a Biren run")
    benchmark = context["kind"] == "benchmark"
    require(context.get("probe_mode") in (("performance",) if benchmark else ("identity",)),
            "invalid probe mode for the Biren contract")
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
    require(set(nodes) == {d["container_node"] for d in devices} | {CONTROL_NODE}, "unexpected device nodes")
    require(environ.get("CUDA_VISIBLE_DEVICES") is None, "unqualified foreign vendor environment")
    return devices


def check_node_identities(devices):
    for device in devices:
        info = Path(device["container_node"]).lstat()
        require(stat.S_ISCHR(info.st_mode) and os.minor(info.st_rdev) == device["device_minor"] and
                os.major(info.st_rdev) == device["device_major"], "node major/minor mismatch")
    require(stat.S_ISCHR(Path(CONTROL_NODE).lstat().st_mode), "management node is not a character device")


def brml_uuid_records(expected_count):
    """pybrml UUID readback over exactly the mounted card set, in driver order."""
    import pybrml
    pybrml.brmlInit()
    count = pybrml.brmlDeviceGetCount()
    count = count.value if hasattr(count, "value") else count
    require(count == expected_count, "pybrml device count differs from the mounted card set")
    records = []
    for index in range(count):
        handle = pybrml.brmlDeviceGetHandleByIndex(index)
        uuid = str(pybrml.brmlDeviceGetUUID(handle)).strip()
        mem = pybrml.brmlDeviceGetMemoryInfo_v2(handle)
        records.append({"index": index, "uuid": uuid,
                        "used_mib_before_mib": int(mem.used) // (2 ** 20)})
    require(len({r["uuid"] for r in records}) == len(records), "pybrml returned duplicate UUIDs")
    return records


def attribution_self_check(torch_module, expected_count):
    """Multi-device guard: each supa index must map to a distinct brml index.

    Day-1 contracts are single-device; this guard exists so a future
    multi-rank registration cannot silently inherit the ascending-order
    assumption without fresh allocation evidence.
    """
    import pybrml
    records = []
    size = 256 * (2 ** 20) // 4
    for supa_index in range(expected_count):
        block = torch_module.zeros(size, device="supa:%d" % supa_index)
        block += 1.0
        torch_module.supa.synchronize()
        samples = []
        for brml_index in range(expected_count):
            handle = pybrml.brmlDeviceGetHandleByIndex(brml_index)
            mem = pybrml.brmlDeviceGetMemoryInfo_v2(handle)
            samples.append(int(mem.used) // (2 ** 20))
        grew = [i for i, used in enumerate(samples) if used - records_expected_baseline(
            records, i) >= 128]
        require(len(grew) == 1 and grew[0] == supa_index,
                "supa:%d allocation attributed to brml index %r" % (supa_index, grew))
        records.append({"supa_index": supa_index, "baseline": samples, "deltas": grew})
        del block
        torch_module.supa.empty_cache()
        torch_module.supa.synchronize()
    return records


def records_expected_baseline(records, brml_index):
    for record in reversed(records):
        if record.get("baseline") is not None and brml_index < len(record["baseline"]):
            return record["baseline"][brml_index]
    return 0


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
        devices = validate_context(context, os.environ, [str(p) for p in Path("/dev/biren").glob("card_*")
                                                         if stat.S_ISCHR(p.lstat().st_mode)] + (
                                     [CONTROL_NODE] if stat.S_ISCHR(Path(CONTROL_NODE).lstat().st_mode) else []))
        check_node_identities(devices)
        manifest = json.loads((runtime.PROFILE / "image-manifest.json").read_text())
        runtime.validate_manifest(manifest, context["image_identity"])
        if context.get("kind") == "benchmark":
            require(hashlib.sha256((args.context.parent / "case-assets.json").read_bytes()).hexdigest()
                    == context["case_assets_sha256"], "case asset contract changed")
        if not args.worker:
            # Keep accelerator initialization out of PID 1, as in the PPU probe.
            worker = subprocess.run([sys.executable, "-S", str(Path(__file__).resolve()),
                                     "--context", str(args.context), "--output", str(output), "--worker"],
                                    timeout=context["timeout"] + 5, check=False)
            return worker.returncode
        # Only after all side-effect-free checks may executable .pth hooks run.
        import site
        site.main()
        # torch-br registers the SUPA PrivateUse1 backend on import; plain
        # torch alone reports no torch.supa attribute (BR_0, 2026-12-01).
        import torch_br  # noqa: F401
        import torch
        lock = runtime.load_lock()
        require(platform.python_version() == lock["python"], "Python version drift")
        require(torch.__version__.split("+")[0] == lock["packages"]["torch"], "torch version drift")
        require(torch.supa.is_available(), "SUPA backend unavailable")
        require(torch.supa.device_count() == len(devices), "visible device count differs from selection")
        records = brml_uuid_records(len(devices))
        observed = [record["uuid"] for record in records]
        bindings = binding_records(devices, observed)  # reject whole set before any allocation
        require([binding["host_physical_id"] for binding in bindings] == sorted(
            binding["host_physical_id"] for binding in bindings),
            "pybrml enumeration order does not ascend with the card index")
        require(torch_br := _import_torch_br(), "torch-br plugin unavailable")
        require(_plugin_version(torch_br) == lock["packages"]["torch-br"], "torch-br version drift")
        if len(devices) > 1:
            attribution = attribution_self_check(torch, len(devices))
            result["attribution"] = attribution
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
        torch.supa.synchronize(device)
        require(tensor.device == device and tensor.cpu().tolist() == [1.0] * 4, "wrong device or tensor readback")
        print("checkpoint: tensor readback passed", flush=True)
        del tensor
        torch.supa.empty_cache()
        torch.supa.synchronize(device)
        faulthandler.cancel_dump_traceback_later()
        libraries = []
        for line in Path("/proc/self/maps").read_text().splitlines():
            parts = line.split(maxsplit=5)
            if len(parts) == 6 and parts[5].startswith("/") and ".so" in parts[5] and any(
                    token in parts[5].lower() for token in ("biren", "supa", "brn", "sudnn")):
                libraries.append(parts[5])
        result.update(status="passed", pid=os.getpid(), local_rank=0, binding=binding,
                      torch_version=torch.__version__, device_name=torch.supa.get_device_properties(index).name,
                      tensor_readback=[1.0] * 4, loaded_biren_libraries=sorted(set(libraries)),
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


def _import_torch_br():
    try:
        import torch_br
        return torch_br
    except ImportError:
        return None


def _plugin_version(module):
    return str(getattr(module, "__version__", "")).split("+")[0]


if __name__ == "__main__":
    raise SystemExit(main())
