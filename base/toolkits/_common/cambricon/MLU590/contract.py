"""Biren MLU590 Toolkit measurement contract: cases, points, and record validation.

Measurement sources are the locked image's own vendor libraries, called from
isolated child processes via ctypes: ``libsublas.so`` GEMM entries and
``libsupa-runtime.so`` memory-transfer/peer APIs, plus in-container ``torch.mlu identity``
capacity queries. No PyTorch and no Base workload.

The dtype capability matrix was probed on the locked image (2026-12-02,
cards 2/6): the legacy ``sublasGemmEx`` entry executes and returns correct
results for FP32,FP32,FP32 only; BF16/BF16,BF16/BF16 and BF16,BF16,FP32
return ``SUBLAS_STATUS_NOT_SUPPORTED`` across the algo sweep, S8/S8 combos
return ``SUBLAS_STATUS_INVALID_VALUE``, and ``sublasLtMatmul`` rejects even
the FP32 heuristic result with ``SUBLAS_STATUS_INVALID_VALUE``. Only the FP32
computation case is therefore registered; the excluded capabilities below
carry that evidence.
"""
import math

SUITE = "biren-brn-toolkit"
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
# d2d-scopy is excluded pending a vendor fix: the sublasvendor-BLAS copy entry is
# unstable in child-process context across driver states -- verified working
# in isolation, then observed as an instant SUBLAS launch failure (rc=719),
# a silent driver-side hang, and an unkillable 99% CPU spin (three separate
# runs, 2026-12-02/03). The runtime-copy path measures reliably.
MEMORY_MODES = ("d2d-runtime",)
P2P_VARIANTS = ("uni-write", "uni-read", "bi-write")
# d2d-runtime charges the runtime copy API 1x payload (it is a copy throughput
# metric); d2d-scopy drives the SuBlas vector-copy kernel and is charged 2x
# payload (read+write device memory traffic), mirroring the P800 two-path
# convention. The two are never merged into one number.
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
# libcnrt 7.7.x on this stack returns unreliable rc from cnrtMemcpyAsync /
# cnrtQueueSync inside the measured child once torch_mlu is loaded; the
# toolkit therefore executes async submissions synchronously and waits on
# cnrtSyncDevice (verified completion path). The measured data movement and
# window structure are unchanged; per-submission overlap is not claimed.
ASYNC_SUBSTITUTION = ("pinned-async points execute as synchronous copies with a device-wide "
                      "barrier on this stack (cnrt async/rc symbols unreliable after torch_mlu "
                      "loads); measured windows unchanged, submission overlap not claimed")
CAPACITY_SCOPE = ("torch.mlu identity reported capacity of each selected card inside the container; "
                  "a static query, not a held allocation and not an OOM stress")


def validate_selection(ids):
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("selection must be nonempty and unique")
    for physical in ids:
        if type(physical) is not int or not 0 <= physical <= 7:
            raise ValueError("physical index must be a HWJ_0 card slot 0..7")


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
    return all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in values)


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
    mounted = sorted(slots, key=lambda s: s['local_index'])
    if [validate_uuid(u) for u in uuids] != [validate_uuid(s['uuid']) for s in mounted]:
        raise ValueError('torch.mlu UUID order differs from the mounted slot table')
    return bindings


def validate_sample_record(record, point, sample_count):
    """Structural gate for one isolated child-process result."""
    if record.get("schema_version") != 1:
        raise ValueError("child record schema mismatch")
    if record.get("point") != point:
        raise ValueError("child record does not belong to this point")
    if record.get("repetition") not in range(1, record.get("repeat_count", 1) + 1):
        raise ValueError("repetition outside the resolved plan")
    identity = record.get("identity", {})
    if not identity.get("pci_matches"):
        raise ValueError("child PCI evidence does not join to host records")
    if "uuid" in identity and not identity.get("uuid_matches"):
        raise ValueError("child UUID evidence does not join to host records")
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
    if point["mode"] == "gemm" and not record.get("correctness", {}).get("passed"):
        raise ValueError("compute child failed its correctness readback")
    if point["mode"] in ("uni-write", "uni-read", "bi-write", "latency") and not record.get("data_verified"):
        raise ValueError("P2P child did not verify transferred data")
    value = record.get("value")
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("child value must be positive and finite")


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
                "source_kind": "sublas-" + COMPUTE_CASES[case]["entry"],
                "sample_count": len(samples), "sample_cv": cv}
    point = record["point"]
    if point["mode"] in ("pageable-sync", "pinned-async") and "latency" not in case:
        return {"field": "bandwidth", "unit": "GB/s", "value": float(record["value"]),
                "source_kind": "supa-runtime", "sample_count": len(record["samples_ns"]),
                "verification": "child-readback" if case in ("interconnect-h2d", "interconnect-d2h") else "not-offered"}
    if point["mode"] in ("d2d-runtime", "d2d-scopy"):
        return {"field": "bandwidth", "unit": "GB/s", "value": float(record["value"]),
                "source_kind": "supa-runtime-copy" if point["mode"] == "d2d-runtime" else "sublas-vendor-BLAS copy",
                "sample_count": len(record["samples_ns"]),
                "verification": "child-readback" if point["mode"] == "d2d-scopy" else "not-offered"}
    if point["mode"] in ("uni-write", "uni-read", "bi-write") and "latency" not in case:
        # P2P bandwidth points: the child records GB/s directly; the old
        # fallback mislabelled them as latency/ns (found 2026-12-08 in the
        # 8-card run audit).
        return {"field": "bandwidth", "unit": "GB/s", "value": float(record["value"]),
                "source_kind": "supa-runtime", "sample_count": len(record["samples_ns"]),
                "verification": "child-readback"}
    return {"field": "latency", "unit": "ns", "value": float(record["value"]),
            "source_kind": "supa-runtime", "sample_count": len(record["samples_ns"]),
            "verification": "child-readback" if point["mode"] in ("uni-write", "uni-read", "bi-write", "latency") else "not-offered"}


def layer_status(values):
    values = list(values)
    if not values:
        return "not-run"
    if "failed" in values:
        return "failed"
    if "partial" in values or "not-run" in values:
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
        "excluded_capabilities": {
            "computation-FP32 / computation-BF16 / computation-FP16 / computation-TF32 / "
            "computation-FP64 / computation-INT8 / computation-FP8": (
                "no usable native path in the locked image's SuBlas (2026-12-02 probes, card_1): "
                "sublasGemmEx returns SUBLAS_STATUS_NOT_SUPPORTED for BF16,BF16,BF16 across the "
                "algo sweep, SUBLAS_STATUS_INVALID_VALUE for BF16,BF16,FP32 and S8,S8,* combos, and "
                "sublasLtMatmul rejects even the FP32 heuristic result. Worse, the FP32,FP32,FP32 "
                "entry that returns rc=0 writes wrong results: on identical input bytes, torch.mm "
                "matches a float64 reference (max err 5e-4 at 256x256) while sublasGemmEx max err "
                "is 34.2 with only column 0 correct; the wrongness is deterministic and scales with "
                "the matrix (size sweep 2..256), and non-square shapes trip inconsistent "
                "SUBLAS_STATUS_INVALID_VALUE validation (lda=k fails, (m,n,m) passes, (m,n,n) "
                "fails). 2x2 happens to be exact. A computation case whose silent wrong output "
                "would still be timed is worse than no case, so none is registered until the "
                "vendor fixes the legacy GEMM entry; re-probe after a SuBlas upgrade."),
            "main_memory-bandwidth d2d-scopy path": (
                "sublasvendor-BLAS copy is unstable in child-process context across driver states "
                "(2026-12-02/03, three runs): instant rc=719 launch failure, silent "
                "driver-side hang, and an unkillable 99% CPU spin; the vector-copy path "
                "passes in isolation so this is a state-dependent library defect. "
                "runtime-copy (1x payload) stays registered; scopy returns after a "
                "vendor fix."),
            "interconnect-succl collectives (AllReduce/Broadcast/...)": (
                "libsuccl 1.13.2 collectives are unusable via direct ctypes on this build "
                "(2026-12-03 probes): single-process succlCommInitAll + succlAllReduce "
                "returns SUCCL_INVALID_USAGE(5) on the adjacent pair (cards 1+2) and "
                "segfaults on the cross-root pair (cards 1+3); the standard multi-process "
                "route (succlGetUniqueId file hand-off + succlCommInitRank x2) hangs "
                "indefinitely in the bootstrap. No collective was measured; register "
                "after a succl fix with vendor guidance on the supported usage model."),
            "interconnect-MPI_intraserver / interconnect-MPI_interserver": (
                "optional multi-process collective case; not registered in this toolkit round"),
        },
        "capacity_scope": CAPACITY_SCOPE,
        "formal_gate": FORMAL_GATE,
        "settings": settings,
    }
