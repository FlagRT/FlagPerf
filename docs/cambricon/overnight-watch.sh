#!/usr/bin/env bash
# Overnight watcher: waits for the already-running 8-card toolkit formal run
# to finish, records its result, then runs every remaining validation task
# sequentially. Fully detached (setsid); survives SSH disconnect.
#
# Launch (from any host that can reach HWJ_0):
#   ssh HWJ_0 'setsid nohup bash /home/zyding/night-watch.sh > /dev/null 2>&1 < /dev/null &'
set -uo pipefail

ROOT=/home/zyding/flagperf-cambricon/FlagPerf
CONFIG=$ROOT/base/configs/cambricon_mlu_torch210.json
IMAGE=cambricon-base/pytorch:v26.04.0-torch2.10.0-torchmlu1.32.2-ubuntu24.04-py312-202611
TK_DIR=$ROOT/base/result/cambricon-8card-formal/20261215T024704Z-21e5b511
TK_CONTAINER=flagperf-toolkit-20261215t024704z-21e5b511
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=/home/zyding/flagperf-cambricon/watch-$STAMP
mkdir -p "$OUT"
STATUS=$OUT/STATUS.txt
LOG=$OUT/watch.log
exec >>"$LOG" 2>&1

say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$STATUS"; }
say "=== watcher start $(date -u +%FT%TZ) out=$OUT"

source "$ROOT/docs/cambricon/recovery.sh" || exit 1

# ---------- stage 1: wait for the running 8-card toolkit ----------
say "WATCH waiting for toolkit container $TK_CONTAINER"
while :; do
  names=$(sudo -n docker ps --format '{{.Names}}') || exit 1
  grep -Fxq "$TK_CONTAINER" <<< "$names" || break
  sleep 60
  recover_orphans
done
say "WATCH toolkit container exited"
if [ -f "$TK_DIR/summary.json" ]; then
  python3 - "$TK_DIR/summary.json" <<'PY' | tee -a "$STATUS"
import json, sys
try:
    s = json.load(open(sys.argv[1]))
    print("TOOLKIT-8CARD", {k: s.get(k) for k in ("status", "measurement_status", "monitoring_status", "diagnosis_status")})
    m = json.load(open(sys.argv[1].replace("summary.json", "toolkit-evidence/manifest.json")))
    tot = ok = 0
    for n, c in m["cases"].items():
        ts = c.get("targets", [])
        p = sum(1 for t in ts if t.get("measurement_status") == "passed")
        tot += len(ts); ok += p
        print("  ", n, c.get("status"), p, "/", len(ts))
    print("  TOTAL measurement passed:", ok, "/", tot)
    sys.exit({"passed": 0, "partial": 2}.get(s.get("status"), 1))
except Exception as exc:
    print("TOOLKIT-8CARD summary unreadable:", exc)
    sys.exit(1)
PY
  record_result "$?"
else
  say "TOOLKIT-8CARD summary missing: $TK_DIR"
  record_result 1
fi
recover_orphans

# ---------- helper ----------
card_free() {
  local i=$1 u v
  u=$(cnmon info -c "$i" 2>/dev/null | grep -A4 'Physical Memory' | grep 'Used' | head -1 | tr -s ' ' | cut -d: -f2 | tr -d ' MiB')
  v=$(cnmon info -c "$i" 2>/dev/null | grep 'MLU Average' | tr -s ' ' | cut -d: -f2 | tr -d ' %')
  [ -n "$u" ] && [ "$u" -le 2048 ] && [ "$v" = "0" ]
}
wait_free() {
  local need=$1 deadline=$(( $(date +%s) + ${2:-60}*60 ))
  while :; do
    recover_orphans
    FREE=()
    for i in 0 1 2 3 4 5 6 7; do card_free "$i" && FREE+=("$i"); done
    [ "${#FREE[@]}" -ge "$need" ] && return 0
    [ "$(date +%s)" -ge "$deadline" ] && return 1
    sleep 120
  done
}

# ---------- stage 2: 8-rank day6 comm ----------
say "STAGE comm8-mpi start (8 cards)"
if wait_free 8 240; then
  say "COMM8 all 8 cards free"
  local_end=$(date -u -d "+2 hours" +%Y-%m-%dT%H:%M:%SZ)
  ( cd "$ROOT/base" && sudo -n env python3 run.py benchmark run --config "$CONFIG" \
      --case interconnect-MPI_intraserver:MLU590 --physical-device-ids 0,1,2,3,4,5,6,7 \
      --nproc-per-node 8 --allow-candidate-runtime --privilege-command "sudo -n" \
      --reservation-end "$local_end" --reservation-reference "watch-comm8" \
      --result-dir "$OUT/comm8-mpi" --timeout 600 --monitor on ) || record_result "$?"
  python3 - "$OUT/comm8-mpi/summary.json" <<'PY' | tee -a "$STATUS"
import json, sys
try:
    s = json.load(open(sys.argv[1]))
    m = json.load(open(sys.argv[1].replace("summary.json", "benchmark-result.json")))
    vals = [round(x["value"], 2) for x in m["metrics"]]
    print("COMM8-MPI", {k: s.get(k) for k in ("status", "measurement_status", "correctness_status")}, "algbw:", vals[:3], "...")
except Exception as exc:
    print("COMM8-MPI unreadable:", exc)
PY
else
  say "COMM8 SKIP: not 8 free cards within 240 min"
  record_result 2
fi

# ---------- stage 3: FP16 re-verify + FP64/INT8 probe records ----------
say "STAGE fp16-reverify start"
if wait_free 1 120; then
  card=${FREE[0]}
  local_end=$(date -u -d "+2 hours" +%Y-%m-%dT%H:%M:%SZ)
  ( cd "$ROOT/base" && sudo -n python3 run.py benchmark run --config "$CONFIG" \
      --case computation-FP16:MLU590 --physical-device-ids "$card" \
      --allow-candidate-runtime --privilege-command "sudo -n" \
      --reservation-end "$local_end" --reservation-reference "watch-fp16" \
      --result-dir "$OUT/fp16-card$card" --timeout 600 --monitor on ) || record_result "$?"
  python3 - "$OUT/fp16-card$card/summary.json" <<'PY' | tee -a "$STATUS"
import json, sys
try:
    s = json.load(open(sys.argv[1]))
    m = json.load(open(sys.argv[1].replace("summary.json", "benchmark-result.json")))
    print("FP16-REVERIFY", {k: s.get(k) for k in ("status", "measurement_status", "correctness_status", "monitoring_status")},
          "TFLOPS:", round(m["metrics"][0]["value"], 2))
except Exception as exc:
    print("FP16-REVERIFY unreadable:", exc)
PY
else
  say "FP16-REVERIFY SKIP"
  record_result 2
fi

# ---------- stage 4: operation daily-scale matrix ----------
say "STAGE operation-daily start"
if wait_free 1 120; then
  card=${FREE[0]}
  ( cd "$ROOT" && sudo -n timeout 14400 python3 operation/run.py run --vendor cambricon --runtime-profile torch210-mlu \
      --device-ids "$card" --dtype FP32 BF16 --workload daily --allow-candidate-runtime \
      > "$OUT/operation-daily.log" 2>&1 ) || record_result "$?"
  d=$(grep -o 'Results: .*' "$OUT/operation-daily.log" | awk '{print $2}' | tail -1)
  if [ -n "$d" ] && [ -f "$d/summary.json" ]; then
    python3 - "$d/summary.json" <<'PY' | tee -a "$STATUS"
import json, sys
try:
    s = json.load(open(sys.argv[1]))
    print("OPERATION-DAILY", s.get("counts"), "run:", sys.argv[1].split("/")[-2])
except Exception as exc:
    print("OPERATION-DAILY unreadable:", exc)
PY
  else
    tail -3 "$OUT/operation-daily.log" | tee -a "$STATUS"
  fi
else
  say "OPERATION-DAILY SKIP"
  record_result 2
fi

say "=== watcher finished $(date -u +%FT%TZ) out=$OUT"
exit "$validation_rc"
