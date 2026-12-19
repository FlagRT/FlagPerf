#!/usr/bin/env bash
set -euo pipefail
BASE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
exec python3 "$BASE/run.py" toolkit run --config "$BASE/configs/cambricon_mlu_torch210.json" --case "interconnect-P2P_intraserver-latency" "$@"
