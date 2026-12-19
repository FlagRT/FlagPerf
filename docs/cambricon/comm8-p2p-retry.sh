#!/usr/bin/env bash
# Historical entrypoint. Day-6 is a single sender/receiver pair.
# For all ordered pairs on eight cards use p2p-8card-full.sh instead.
set -uo pipefail
ROOT=/home/zyding/flagperf-cambricon/FlagPerf
CONFIG=$ROOT/base/configs/cambricon_mlu_torch210.json
if [[ ! ${1:-} =~ ^([0-7]),([0-7])$ ]] || [[ ${BASH_REMATCH[1]} == "${BASH_REMATCH[2]}" ]]; then
  echo "Usage: bash $0 CARD_A,CARD_B (two different physical IDs, 0..7)" >&2
  exit 2
fi
cards=$1
OUT=/home/zyding/flagperf-cambricon/comm-p2p-$(date -u +%Y%m%dT%H%M%SZ)-$$
mkdir "$OUT" || exit 1
exec >>"$OUT/retry.log" 2>&1
source "$ROOT/docs/cambricon/recovery.sh" || exit 1
cd "$ROOT/base" || exit 1
for ((attempt=1; attempt<=72; attempt++)); do
  if ((attempt > 1)); then
    sleep 600
    recover_orphans
  fi
  dir=$OUT/attempt-$attempt
  end=$(date -u -d '+3 hours' +%Y-%m-%dT%H:%M:%SZ)
  sudo -n python3 run.py benchmark run --config "$CONFIG" \
    --case interconnect-P2P_intraserver:MLU590 --physical-device-ids "$cards" \
    --nproc-per-node 2 --allow-candidate-runtime --privilege-command "sudo -n" \
    --reservation-end "$end" --reservation-reference "comm-p2p-retry" \
    --result-dir "$dir" --timeout 600 --monitor on
  if [[ -f "$dir/summary.json" ]]; then
    status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$dir/summary.json")
    if [[ $status == passed || $status == partial ]]; then exit 0; fi
  fi
  recover_orphans
done
exit 1
