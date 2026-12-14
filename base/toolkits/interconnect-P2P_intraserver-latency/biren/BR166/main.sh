#!/usr/bin/env bash
set -euo pipefail
BASE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
exec python3 "$BASE/run.py" toolkit run --config "$BASE/configs/biren_brn_torch280.yaml" --case "interconnect-P2P_intraserver-latency" "$@"
