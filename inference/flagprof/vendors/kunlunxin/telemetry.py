# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
# Licensed under the Apache License, Version 2.0.
"""Kunlunxin P800 telemetry over the CUDA-compat stack's NVML-compatible
interface.

The XPU stack bundles an NVML-ABI-compatible library inside its Python
packages (libxpunvidia-ml.so, driver ABI 515.58.kunlun): utilization,
memory, temperature and power are queryable with the standard nvml*
symbols (verified on P800 OAM x8, driver 5.0.21.47). This provider reuses
the NVIDIA NVML reader pointed at that library.

Library discovery, UUID reads and error aggregation are shared with the
target-side identity (flagprof.telemetry.nvml_compat). Diagnose an
unreachable library with ``flagprof telemetry check --vendor kunlunxin``.
"""
from flagprof.telemetry.nvml_compat import CompatibleStack

# The XPU vendor tree's documented install paths, tried before the shared
# standard sonames.
XPU_LIBRARY_PATHS = ('/usr/local/xpu/lib/libxpunvidia-ml.so', 'libxpunvidia-ml.so')
STACK = CompatibleStack('kunlunxin', ('P800', 'P800 OAM', 'Kunlun P800 OAM'), XPU_LIBRARY_PATHS)
Provider = STACK.provider


def default_topology():
    """The monitor sidecar always runs on the training node.

    With the NVML-compatible library reachable it samples chip telemetry;
    without it the sidecar still samples host/procfs and records
    device_telemetry=unavailable plus the provider error, so a node without
    the library keeps host-level monitoring instead of none.
    """
    return 'local'
