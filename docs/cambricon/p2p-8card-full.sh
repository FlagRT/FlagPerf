#!/usr/bin/env bash
# 8-card Toolkit P2P segment full run (the segment the 4h-budget container
# could not finish). Runs ONLY the two P2P cases at repeat 5 + minimum-15s
# with a 12h host budget, detached via setsid.
#
#   ssh HWJ_0 'setsid nohup bash /home/zyding/flagperf-cambricon/FlagPerf/docs/cambricon/p2p-8card-full.sh > /dev/null 2>&1 < /dev/null &'
set -uo pipefail

ROOT=/home/zyding/flagperf-cambricon/FlagPerf
CONFIG=$ROOT/base/configs/cambricon_mlu_torch210.json
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=$ROOT/base/result/cambricon-8card-p2p-full/$STAMP-$$
LOG=/home/zyding/p2p8-$(date -u +%H%M%S).log
exec >>"$LOG" 2>&1

echo "=== 8-card P2P full start $(date -u +%FT%TZ) out=$OUT"

source "$ROOT/docs/cambricon/recovery.sh" || exit 1

# verify all 8 cards free before starting
free=1
for i in 0 1 2 3 4 5 6 7; do
  used=$(cnmon info -c $i 2>/dev/null | grep -A4 'Physical Memory' | grep 'Used' | head -1 | tr -s ' ' | cut -d: -f2 | tr -d ' MiB')
  [[ "$used" =~ ^[0-9]+$ ]] && [ "$used" -le 2048 ] || { echo "card $i busy or unreadable"; exit 1; }
done
echo "all 8 cards free"

cd "$ROOT/base" || exit 1
sudo -n python3 run.py toolkit run --config "$CONFIG" \
  --physical-device-ids 0,1,2,3,4,5,6,7 \
  --allow-candidate-runtime --privilege-command "sudo -n" \
  --repeat 5 --minimum-seconds 15 \
  --compute-monitor on --data-movement-monitor on \
  --case interconnect-P2P_intraserver --case interconnect-P2P_intraserver-latency \
  --result-root "$OUT" --timeout 43200
rc=$?
echo "toolkit rc=$rc"

# summary
R=$(ls -dt "$OUT"/*/ 2>/dev/null | head -1)
if [ -n "$R" ] && [ -f "$R/summary.json" ]; then
  result=0
  check_result "$rc" "$R/summary.json" || result=$?
  if ((result != 0 && result != 2)); then exit 1; fi
  python3 - "$R/summary.json" "$R/toolkit-evidence/manifest.json" <<'PY' | tee -a "$LOG"
import json, sys
try:
    s = json.load(open(sys.argv[1]))
    m = json.load(open(sys.argv[2]))
    print("P2P-8CARD", {k: s.get(k) for k in ("status", "measurement_status", "monitoring_status", "diagnosis_status")})
    tot = ok = 0
    for n, c in m["cases"].items():
        ts = c.get("targets", [])
        p = sum(1 for t in ts if t.get("measurement_status") == "passed")
        tot += len(ts); ok += p
        print("  ", n, c.get("status"), p, "/", len(ts))
    print("  TOTAL:", ok, "/", tot)
except Exception as exc:
    print("P2P-8CARD summary unreadable:", exc)
    sys.exit(1)
PY
  if (($? != 0)); then exit 1; fi
else
  exit 1
fi
echo "=== 8-card P2P full done $(date -u +%FT%TZ) rc=$rc"
exit "$rc"
