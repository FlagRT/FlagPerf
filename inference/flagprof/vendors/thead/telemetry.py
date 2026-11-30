# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
# Licensed under the Apache License, Version 2.0.
"""PPU telemetry over the CUDA-compat stack's NVML-compatible interface.

The PPU driver ships an NVML-ABI-compatible library (at
/usr/lib64/libnvidia-ml.so on the verified host): utilization, memory,
temperature and power are queryable with the standard nvml* symbols
(verified on PPU-ZW810E, driver 1.5.1-1d747a). This provider reuses the
NVIDIA NVML reader with that library; per-vendor identity naming stays
honest (PPU-ZW810E).

Library discovery, UUID reads and error aggregation are shared with the
target-side identity (flagprof.telemetry.nvml_compat). Diagnose an
unreachable library with ``flagprof telemetry check --vendor thead``.
"""
from flagprof.telemetry.nvml_compat import CompatibleStack

STACK = CompatibleStack('thead', ('PPU-ZW810E',))
Provider = STACK.provider


def default_topology():
    """The monitor sidecar always runs on the training node.

    With the NVML-compatible library reachable it samples chip telemetry;
    without it the sidecar still samples host/procfs and records
    device_telemetry=unavailable plus the provider error, so a node without
    the mounted library keeps host-level monitoring instead of none.
    """
    return 'local'
