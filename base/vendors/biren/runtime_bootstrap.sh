#!/usr/bin/env bash
# Biren bounded identity bootstrap. The image's bashrc sources
# brsw_set_env.sh on interactive shells only, so the probe sources it
# explicitly. That vendor script reads undefined variables (e.g.
# C_INCLUDE_PATH at line 215), so it must run with nounset disabled:
# under `set -u` it terminates the shell before the probe starts (BR_0,
# 2026-12-01). The driver log directory moves to the writable tmpfs so a
# read-only root cannot break brsmi/torch-br startup on log creation.
set -eo pipefail
VENDOR_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
set +u
# shellcheck disable=SC1091
source /usr/local/birensupa/sdk/latest/scripts/brsw_set_env.sh >/dev/null 2>&1 || true
set -u
export BIREN_LOG_DIR="${BIREN_LOG_DIR:-/tmp/birenlog}"
mkdir -p "$BIREN_LOG_DIR" 2>/dev/null || true
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
exec python3 -S "$VENDOR_ROOT/container_probe.py" "$@"
