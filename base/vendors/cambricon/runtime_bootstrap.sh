#!/usr/bin/env bash
# Cambricon bounded identity bootstrap. The locked image needs no vendor
# envsetup (torch_mlu imports cleanly, day-1 probe 2026-12-14), so this only
# pins the Python flags and execs the probe. The container root filesystem is
# read-only; the probe writes only to its mounted output directory.
set -eo pipefail
VENDOR_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
exec python3 -S "$VENDOR_ROOT/container_probe.py" "$@"
