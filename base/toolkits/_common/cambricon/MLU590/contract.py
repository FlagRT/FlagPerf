# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Cambricon MLU590 Toolkit measurement contract: cases, points, and record validation.

Measurement sources are the locked image's own vendor libraries, called from
isolated child processes via ctypes: ``libcnrt.so`` memory-transfer/peer
APIs (cnrtMemcpy/cnrtMemcpyPeer), plus in-container
``torch.mlu`` uuid identity and capacity queries. No vendor-BLAS entry is
registered — the CNNL matmul precision is certified through the torch path
by the Base computation cases (FP32 rel <= 1.1e-7, BF16 rel <= 6.1e-3,
2026-12-14), so the toolkit carries the data-plane cases only.
"""
import math
from statistics import median

SUITE = "cambricon-mlu-toolkit"
VENDOR = "cambricon"
CHIP = "MLU590"

CASES = (
    "interconnect-h2d",
    "interconnect-d2h",
    "interconnect-h2d-latency",
    "interconnect-d2h-latency",
    "main_memory-bandwidth",
    "main_memory-capacity",
    "interconnect-P2P_intraserver",
    "interconnect-P2P_intraserver-latency",
)

COMPUTE_CASES = {
    # No vendor-BLAS toolkit entry is registered for the MLU590: the CNNL
    # matmul precision is certified through the torch path by the Base
    # computation cases (FP32 rel <= 1.1e-7, BF16 rel <= 6.1e-3, 2026-12-14),
    # so the toolkit carries the data-plane cases only.
}

# Transfer modes registered per case; the runner dispatch keys off these
# tuples, so a mode added without a registered route fails the
# routing-completeness guard test instead of surfacing on hardware.
TRANSFER_MODES = {
    "interconnect-h2d": ("pageable-sync", "pinned-async"),
    "interconnect-d2h": ("pageable-sync", "pinned-async"),
}
LATENCY_SIZES = (512, 4096, 65536, 1048576)
LATENCY_MODES = ("pageable-sync", "pinned-async")
# d2d-scopy has no registered route: no vendor-BLAS copy entry exists in the
# toolkit contract for this stack (the data plane is cnrtMemcpy/cnrtMemcpyPeer;
# task mode names are case-family vocabulary shared across vendors). The
# runtime-copy path measures via cnrtMemcpy on-device.
MEMORY_MODES = ("d2d-runtime",)
P2P_VARIANTS = ("uni-write", "uni-read", "bi-write")
# d2d-runtime charges the runtime copy API 1x payload (it is a copy throughput
# metric). d2d-scopy (the vendor-BLAS vector-copy mode on stacks that have one,
# charged 2x payload) has no registered route here and stays listed only as
# shared task vocabulary. The two are never merged into one number.
BANDWIDTH_MULTIPLIER = {"pageable-sync": 1, "pinned-async": 1,
                        "d2d-runtime": 1, "d2d-scopy": 2,
                        "uni-write": 1, "uni-read": 1, "bi-write": 2}
P2P_LATENCY_BYTES = 65536

PAYLOAD_MIB_RANGE = (1, 32768)
P2P_BYTES_RANGE = (1048576, 1073741824)
MATRIX_SIZE_RANGE = (64, 8192)
COMPUTE_SAMPLES_RANGE = (25, 100000)
TRANSFER_SAMPLES_RANGE = (5, 1000)
LATENCY_SAMPLES_RANGE = (5, 1000)
P2P_SAMPLES_RANGE = (5, 1000)
SMOKE = {"payload_mib": 64, "matrix_size": 256, "compute_samples": 25,
         "transfer_samples": 5, "latency_samples": 5, "p2p_samples": 5}

# Formal gate wording shared with the acceptance language; registered here so
# plans, evidence and reports quote one source.
FORMAL_GATE = ("idle resources, five independent repetitions, sufficient concurrent "
               "monitor, correctness and cleanup; shared-card runs stay exploratory")
# The shared mode name is retained for compatibility. The native call used
# on this stack is synchronous, followed by a device-wide completion barrier.
ASYNC_SUBSTITUTION = ("pinned-async points execute as synchronous copies with a device-wide "
                      "barrier on this stack; submission overlap not claimed")
CAPACITY_SCOPE = ("torch.mlu identity reported capacity of the first selected card inside the container; "
                  "a static query, not a held allocation and not an OOM stress")


def validate_selection(ids):
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("selection must be nonempty and unique")
    for physical in ids:
        if type(physical) is not int or not 0 <= physical <= 7:
            raise ValueError("physical index must be an MLU590 card slot 0..7")


def case_points(case, ids, payload_mib=512, p2p_bytes=33554432):
    """Logical measurement points; never inferred, never reordered.

    Data-movement cases (transfers, latencies, memory bandwidth/capacity)
    are measured on the FIRST selected card only -- they characterize the
    host/device path, and repeating them on every card adds runtime without
    information (operator request 2026-12-07). P2P cases contribute directed
    points over every ordered pair (both directions of every unordered pair):
    each direction is measured explicitly and neither is derived from the
    other, which is exactly the 8-card communication scope.
    """
    validate_selection(ids)
    per_card = ids[:1]
    points = []
    if case in COMPUTE_CASES:
        points.extend({"mode": "gemm", "dtype": COMPUTE_CASES[case]["dtype"], "source": i}
                      for i in per_card)
    elif case in TRANSFER_MODES:
        points.extend({"mode": mode, "bytes": payload_mib * 1048576, "source": i}
                      for i in per_card for mode in TRANSFER_MODES[case])
    elif case in ("interconnect-h2d-latency", "interconnect-d2h-latency"):
        points.extend({"mode": mode, "bytes": size, "source": i}
                      for i in per_card for mode in LATENCY_MODES for size in LATENCY_SIZES)
    elif case == "main_memory-bandwidth":
        points.extend({"mode": mode, "bytes": payload_mib * 1048576, "source": i}
                      for i in per_card for mode in MEMORY_MODES)
    elif case == "main_memory-capacity":
        points.extend({"mode": "capacity-query", "source": i} for i in per_card)
    elif case == "interconnect-P2P_intraserver":
        points.extend({"mode": variant, "bytes": p2p_bytes, "source": s, "destination": d}
                      for s in sorted(ids) for d in sorted(ids) if s != d
                      for variant in P2P_VARIANTS)
    elif case == "interconnect-P2P_intraserver-latency":
        points.extend({"mode": "latency", "bytes": P2P_LATENCY_BYTES, "source": s, "destination": d}
                      for s in sorted(ids) for d in sorted(ids) if s != d)
    else:
        raise ValueError("unregistered case: " + case)
    return points


def target_name(point, repetition):
    """Stable evidence directory name; encode full point identity to stay unique."""
    if "destination" in point:
        shape = "%s-%d-to-%d" % (point["mode"], point["source"], point["destination"])
    else:
        shape = "%s-%d" % (point["mode"], point["source"])
    if "dtype" in point:
        shape += "-" + point["dtype"]
    if point["mode"] in ("pageable-sync", "pinned-async") and "bytes" in point:
        shape += "-%db" % point["bytes"]
    return "point/%s/rep-%d" % (shape, repetition)


def _positive_finite(values):
    return all(type(v) is int and v > 0 for v in values)


def point_bindings(point, slots, visible_slots):
    """Join host IDs to mounted device indices, then to the ordered visibility mask.

    Three identity layers stay separate (reviewer fix mirrored from the Biren
    toolkit): the host physical slot, the mounted index inside the container,
    and the runtime ordinal the visibility mask assigns. Every layer must
    agree through UUID and PCI before a measurement point runs.
    """
    from base.vendors.cambricon.provider import validate_uuid

    validate_selection([s['host_physical_id'] for s in slots])
    mounted = sorted(slots, key=lambda s: s['host_physical_id'])
    if any(type(s['local_index']) is not int or s['local_index'] != i for i, s in enumerate(mounted)):
        raise ValueError('mounted indices must match driver order')
    uuids = [validate_uuid(s['uuid']) for s in mounted]
    pcis = [s['pci_bdf'].strip().lower() for s in mounted]
    if len(set(uuids)) != len(slots) or len(set(pcis)) != len(slots) or not all(pcis):
        raise ValueError('ambiguous mounted UUID or PCI identity')

    visible = {}
    for ordinal, slot in enumerate(visible_slots):
        index = slot['local_index']
        physical = slot['host_physical_id']
        if (type(index) is not int or not 0 <= index < len(mounted)
                or type(physical) is not int or physical in visible
                or physical != mounted[index]['host_physical_id']
                or validate_uuid(slot['uuid']) != uuids[index]
                or slot['pci_bdf'].strip().lower() != pcis[index]):
            raise ValueError('visible slot does not uniquely match a mounted device')
        visible[physical] = dict(host_physical_id=physical, mounted_index=index,
                                 runtime_ordinal=ordinal, pci_bdf=pcis[index], uuid=uuids[index],
                                 entity='chip:' + uuids[index])
    endpoints = [point['source']]
    if 'destination' in point:
        endpoints.append(point['destination'])
    if any(type(key) is not int or key not in visible for key in endpoints) or len(set(endpoints)) != len(endpoints):
        raise ValueError('point endpoints must identify distinct visible cards')
    return [visible[key] for key in endpoints]


def verify_point_identity(point, slots, visible_slots, pcis, uuids):
    from base.vendors.cambricon.provider import validate_uuid
    bindings = point_bindings(point, slots, visible_slots)
    if pcis != [slot['pci_bdf'].strip().lower() for slot in visible_slots]:
        raise ValueError('runtime PCI order differs from the visibility mask')
    if [validate_uuid(u) for u in uuids] != [validate_uuid(s['uuid']) for s in visible_slots]:
        raise ValueError('torch.mlu UUID order differs from the visibility mask')
    return bindings


def validate_sample_record(record, point, sample_count, *, slots=None, visible_slots=None,
                           case=None, minimum_seconds=0):
    """Structural gate for one isolated child-process result.

    The uuid-only join replaces the PCI evidence the Biren stack provides:
    libcnrt 7.7.x exposes no PCI bus-id query, so child identity is the
    torch.mlu device_properties uuid read against the cnmon-derived slot
    table, and the verified point bindings must match the requested endpoints.
    """
    if record.get("schema_version") != 1:
        raise ValueError("child record schema mismatch")
    if record.get("point") != point:
        raise ValueError("child record does not belong to this point")
    if record.get("repetition") not in range(1, record.get("repeat_count", 1) + 1):
        raise ValueError("repetition outside the resolved plan")
    identity = record.get("identity", {})
    if identity.get("uuid_matches") is not True:
        raise ValueError("child UUID evidence does not join to host records")
    if slots is not None:
        expected = point_bindings(point, slots, visible_slots)
        if identity.get('observed_uuids') != [s['uuid'] for s in visible_slots]:
            raise ValueError('observed UUIDs differ from the visibility mask')
        if identity.get('bindings') != expected:
            raise ValueError('child bindings differ from the requested physical endpoints')
        if point['mode'] == 'capacity-query' and record.get('uuid') != expected[0]['uuid']:
            raise ValueError('capacity belongs to a different physical device')
    for field in ("started_monotonic_ns", "finished_monotonic_ns"):
        if type(record.get(field)) is not int or record[field] <= 0:
            raise ValueError("missing measurement window timestamp: " + field)
    if record["finished_monotonic_ns"] <= record["started_monotonic_ns"]:
        raise ValueError("measurement window is empty or reversed")
    samples = record.get("samples_ns")
    # minimum-seconds extends the window past the plan count, so the plan
    # count is a floor, not an equality.
    if not isinstance(samples, list) or len(samples) < sample_count or not _positive_finite(samples):
        raise ValueError("samples missing, short of the plan count, or not positive-finite")
    value = record.get("value")
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("child value must be positive and finite")
    mode = point["mode"]
    if mode == "capacity-query":
        if record.get("unit") != "MiB" or value != record.get("capacity_mib", {}).get("total_memory_mib"):
            raise ValueError("capacity value differs from the query")
        return
    if (record.get("data_verified") is not True or type(record.get("verified_samples")) is not int
            or record["verified_samples"] != len(samples)):
        raise ValueError("child did not verify transferred data")
    elapsed = record["finished_monotonic_ns"] - record["started_monotonic_ns"]
    if elapsed < math.ceil(minimum_seconds * 1e9):
        raise ValueError("measurement window shorter than the requested minimum")
    if sum(samples) > elapsed:
        raise ValueError("sample durations exceed the measurement window")
    multiplier = 1 if mode == "latency" else BANDWIDTH_MULTIPLIER[mode]
    if (type(record.get("payload_multiplier")) is not int or record["payload_multiplier"] != multiplier
            or record.get("payload_bytes") != point["bytes"]):
        raise ValueError("payload size or multiplier differs from the case contract")
    latency = mode == "latency" or (case is not None and "latency" in case)
    median_ns = median(samples)
    expected_value = median_ns if latency else point["bytes"] * multiplier / median_ns
    if (record.get("unit") != ("ns" if latency else "GB/s")
            or not math.isclose(value, expected_value, rel_tol=1e-12)):
        raise ValueError("metric cannot be recomputed from child samples")


def samples_for(case, point, settings):
    if case in COMPUTE_CASES:
        return settings['compute_samples'], settings['compute_timeout'], 1
    if 'latency' in case and point['mode'] in ('pageable-sync', 'pinned-async'):
        return settings['latency_samples'], settings['command_timeout'], 1
    if point['mode'] in ('pageable-sync', 'pinned-async'):
        return settings['transfer_samples'], settings['command_timeout'], 1
    if point['mode'] in MEMORY_MODES:
        return settings['transfer_samples'], settings['command_timeout'], BANDWIDTH_MULTIPLIER[point['mode']]
    if point['mode'] in P2P_VARIANTS:
        return settings['p2p_samples'], settings['command_timeout'], BANDWIDTH_MULTIPLIER[point['mode']]
    if point['mode'] == 'latency':
        return settings['p2p_samples'], settings['command_timeout'], 1
    if point['mode'] == 'capacity-query':
        return 1, settings['command_timeout'], 1
    raise ValueError('unroutable case/point: %s %s' % (case, point['mode']))


def point_metrics(child, case, point, repetition, settings, directory, root):
    """Derive the same metric rows in the isolated runner and host audit."""
    out_path = directory / 'child-record.json'
    if point['mode'] == 'capacity-query':
        source = out_path.relative_to(root).as_posix()
        metrics = [{'field': 'Memory Usage/' + key, 'source': source,
                              'source_kind': 'torch.mlu identity', 'value': value, 'unit': 'MiB', 'point': point,
                              'repetition': repetition, 'scope': 'reported capacity query; not held allocation or OOM stress'}
                             for key, value in child['capacity_mib'].items()]
        metrics.append({'field': 'Memory Capacity', 'source': source,
                                  'source_kind': 'torch.mlu identity', 'value': child['value'], 'unit': 'MiB',
                                  'point': point, 'repetition': repetition,
                                  'scope': 'reported total capacity; static query'})
    else:
        metric = metric_from_record(child, case, settings['matrix_size'])
        metric['point'] = point
        metric['repetition'] = repetition
        metric['source'] = directory.relative_to(root).as_posix() + '/samples.json'
        metrics = [metric]
    return metrics


def metric_from_record(record, case, matrix_size):
    """One metric row; unit and formula come from the registered case family.

    Metric rows stay small: raw per-call samples live in the point directory
    (samples.json); rows carry summaries.
    """
    if case in COMPUTE_CASES:
        samples = sorted(record["samples_ns"])
        median_ns = samples[len(samples) // 2]
        mean = sum(samples) / len(samples)
        cv = (sum((s - mean) ** 2 for s in samples) / (len(samples) - 1)) ** 0.5 / mean if len(samples) > 1 else None
        return {"field": "throughput", "unit": "TFLOPS",
                "value": 2.0 * matrix_size ** 3 / median_ns / 1000.0,
                "source_kind": "cnnl-" + COMPUTE_CASES[case]["entry"],
                "sample_count": len(samples), "sample_cv": cv}
    point = record["point"]
    latency = "latency" in case
    return {"field": "latency" if latency else "bandwidth", "unit": "ns" if latency else "GB/s",
            "value": float(record["value"]), "sample_count": len(record["samples_ns"]),
            "source_kind": "cnrt-runtime-copy" if point["mode"] == "d2d-runtime" else "cnrt-runtime",
            "verification": "child-readback" if record.get("data_verified") is True else "not-offered"}


def layer_status(values):
    values = list(values)
    if not values:
        return "not-run"
    if "failed" in values:
        return "failed"
    if any(value != "passed" for value in values):
        return "partial"
    return "passed"


def contract_record(settings):
    """Machine-readable contract snapshot stored in every run's evidence."""
    return {
        "schema_version": 1,
        "suite": SUITE,
        "vendor": VENDOR,
        "chip": CHIP,
        "cases": list(CASES),
        "compute_entries": {case: COMPUTE_CASES[case]["entry"] for case in COMPUTE_CASES},
        "transfer_modes": {case: list(modes) for case, modes in TRANSFER_MODES.items()},
        "latency_sizes": list(LATENCY_SIZES),
        "memory_modes": list(MEMORY_MODES),
        "p2p_variants": list(P2P_VARIANTS),
        "bandwidth_multiplier": dict(BANDWIDTH_MULTIPLIER),
        "async_substitution": ASYNC_SUBSTITUTION,
        "measurement_revision": 3,
        "excluded_capabilities": {
            "computation-* (all precisions)": (
                "no vendor-BLAS entry is registered in the MLU590 toolkit: the CNNL matmul "
                "precision is certified through the torch path by the Base computation cases "
                "(FP32 62.12 / FP16 220.4 / BF16 228.13 TFLOPS, all three-layer passed; "
                "2026-12-14/15, HWJ_0), so the toolkit carries the data-plane cases only. "
                "FP64 executes at fp32 precision (probe 3e-6), TF32 is wired but the strict-fp32 "
                "worker makes the case semantics mismatched, and INT8 has no torch.mm entry on "
                "this stack -- all three stay unregistered with reasons recorded in the Base provider."),
            "main_memory-bandwidth d2d-scopy path": (
                "no vendor-BLAS copy entry exists on the MLU590 toolkit contract; the "
                "on-device runtime copy (cnrtMemcpy, 1x payload) stays registered as "
                "d2d-runtime."),
            "interconnect-MPI_intraserver / interconnect-MPI_interserver": (
                "optional multi-process collective case; not registered in this toolkit round"),
        },
        "capacity_scope": CAPACITY_SCOPE,
        "formal_gate": FORMAL_GATE,
        "settings": settings,
    }
