#!/usr/bin/env bash
# Cambricon MLU590 overnight full-validation runner (run on HWJ_0, detached).
#
#   setsid nohup bash docs/cambricon/run-all-night.sh [--out DIR] < /dev/null >/dev/null 2>&1 &
#
# Runs every remaining validation task sequentially, logging one line per
# stage into $OUT/STATUS.txt and verbose logs into $OUT/night.log. A stage
# that fails or finds no free cards records the fact and the script continues.
# Stages:
#   base        computation-FP32/BF16 qualification on one free card
#   training    full 5-category re-verify (classification, CTR 7 arch,
#               causal-lm, embedding, rerank, 2-rank DDP) in containers
#   comm-2      day6 interconnect-MPI_intraserver + interconnect-P2P_intraserver (2 ranks)
#   toolkit     executor smoke (2 cards) then 2-card formal (repeat 5, min-seconds 15)
#   operation   full matrix (all cases, FP32+BF16, smoke) on one free card
#   inference   record -> import on a tiny torch.mlu target
#   dtype-probe FP16/FP64/BF16/INT8 matmul probe (KPI only, not registered)
#   comm-8      8-rank day6 allreduce + P2P (only if all 8 cards are free at that moment)
set -uo pipefail

ROOT=${ROOT:-/home/zyding/flagperf-cambricon/FlagPerf}
CONFIG=$ROOT/base/configs/cambricon_mlu_torch210.json
IMAGE=cambricon-base/pytorch:v26.04.0-torch2.10.0-torchmlu1.32.2-ubuntu24.04-py312-202611
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=${OUT:-/home/zyding/flagperf-cambricon/night-$STAMP}
mkdir -p "$OUT"
LOG=$OUT/night.log
exec >>"$LOG" 2>&1
STATUS=$OUT/STATUS.txt
: > "$STATUS"

say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$STATUS"; }
say "=== night run start $(date -u +%FT%TZ) root=$ROOT out=$OUT"

cleanup_stale() {
  local names
  names=$(sudo -n docker ps --format '{{.Names}}' 2>/dev/null | grep -E '^flagperf-' || true)
  if [ -n "$names" ]; then echo "$names" | xargs -r sudo -n docker rm -f >/dev/null 2>&1 || true; fi
  sudo -n rm -f /tmp/flagperf-cambricon-*.lock /tmp/flagperf-base-device-leases/*.lock 2>/dev/null || true
}

card_free() {
  local i=$1 u v
  u=$(cnmon info -c "$i" 2>/dev/null | grep -A4 'Physical Memory' | grep 'Used' | head -1 | tr -s ' ' | cut -d: -f2 | tr -d ' MiB')
  v=$(cnmon info -c "$i" 2>/dev/null | grep 'MLU Average' | tr -s ' ' | cut -d: -f2 | tr -d ' %')
  [ -n "$u" ] && [ "$u" -le 2048 ] && [ "$v" = "0" ]
}
FREE=()
refresh_free() {
  FREE=()
  for i in 0 1 2 3 4 5 6 7; do card_free "$i" && FREE+=("$i"); done
  echo "free cards: ${FREE[*]:-none}"
}
wait_free() {  # wait_free NEED TIMEOUT_MIN
  local need=$1 deadline=$(( $(date +%s) + ${2:-60}*60 ))
  while :; do
    refresh_free
    if [ "${#FREE[@]}" -ge "$need" ]; then return 0; fi
    [ "$(date +%s)" -ge "$deadline" ] && return 1
    sleep 60
  done
}

# ---------- base ----------
stage_base() {
  say "stage base start"
  if ! wait_free 1 180; then say "BASE SKIP: no free card within 180 min"; return; fi
  local card=${FREE[0]}
  say "BASE card $card"
  local case tag d end
  for case in computation-FP32:MLU590 computation-BF16:MLU590; do
    tag=${case%%:*}; d=$OUT/base-$tag-card$card
    end=$(date -u -d "+2 hours" +%Y-%m-%dT%H:%M:%SZ)
    ( cd "$ROOT/base" && sudo -n env python3 run.py benchmark run --config "$CONFIG" --case "$case" \
        --physical-device-ids "$card" --allow-candidate-runtime --privilege-command "sudo -n" \
        --reservation-end "$end" --reservation-reference "night-run" \
        --result-dir "$d" --timeout 600 --monitor on ) || true
    python3 - "$d/summary.json" <<'PY' | tee -a "$STATUS"
import json, sys
try:
    s = json.load(open(sys.argv[1]))
    print("BASE", sys.argv[1].split("/")[-2], {k: s.get(k) for k in ("status", "measurement_status", "correctness_status", "monitoring_status")})
except Exception as exc:
    print("BASE summary unreadable:", exc)
PY
  done
  say "stage base done"
}

# ---------- training ----------
train_one() {  # train_one NAME DEVICE_IDS "args"...
  local name=$1 cards=$2; shift 2
  local devargs=""
  IFS=',' read -ra cs <<< "$cards"
  for c in "${cs[@]}"; do devargs="$devargs --device=/dev/cambricon_dev$c"; done
  sudo -n docker run --rm --network none $devargs --device=/dev/cambricon_ctl --device=/dev/cambricon_gdr \
    -v "$ROOT:/w" -v /home/zyding/models:/models:ro -v /tmp/trainout-mlu:/tmp/trainout \
    --entrypoint bash "$IMAGE" -lc "mkdir -p /tmp/trainout; cd /w && timeout 1500 python3 training/run.py $* --device mlu:0 --steps 3 --outputs /tmp/trainout/$name" 2>&1 \
    | grep -viE 'warning|warn|deprecat' | tail -1 | tee -a "$STATUS" || true
}

stage_training() {
  say "stage training start"
  if ! wait_free 1 60; then say "TRAINING SKIP: no free card"; return; fi
  local c=${FREE[0]}
  train_one n-cls "$c" "--task classification"
  for arch in widedeep din deepfm lightgcn dlrm sasrec bst; do
    train_one "n-ctr-$arch" "$c" "--task ctr --ctr-arch $arch"
  done
  if sudo -n test -f /tmp/trainout/lm-mlu/training-result.json || sudo -n test -d /home/zyding/models/qwen2.5-0.5b-instruct; then
    train_one n-lm "$c" "--task causal-lm --model hf:/models/qwen2.5-0.5b-instruct"
  fi
  if sudo -n test -f /tmp/trainout/emb-groups.jsonl; then
    train_one n-emb "$c" "--task embedding --model hf:/models/bge-small-zh-v1.5 --inputs /tmp/trainout/emb-groups.jsonl"
  fi
  if sudo -n test -d /tmp/trainout/rr-train-package; then
    train_one n-rr "$c" "--task rerank --model hf:/models/qwen3-reranker-0.6b --package /tmp/trainout/rr-train-package --rerank-score causal_yesno"
  fi
  # 2-rank DDP (needs two free cards)
  if wait_free 2 30; then
    local c1=${FREE[0]} c2=${FREE[1]}
    local pkg=/tmp/trainout/ctr-widedeep-default-package
    sudo -n docker run --rm --network none --device=/dev/cambricon_dev$c1 --device=/dev/cambricon_dev$c2 \
      --device=/dev/cambricon_ctl --device=/dev/cambricon_gdr -v "$ROOT:/w" -v /tmp/trainout-mlu:/tmp/trainout \
      --entrypoint bash "$IMAGE" -lc "cd /w && timeout 1200 python3 -m torch.distributed.run --nproc-per-node=2 --master-port=29777 training/run.py --task ctr --ctr-arch widedeep --device mlu:0 --ddp --backend cncl --package /tmp/trainout/ctr-widedeep-default-package --steps 3 --outputs /tmp/trainout/n-ddp2" 2>&1 \
      | grep -viE 'warning|warn|deprecat' | grep -E 'status|complete' | tail -2 | tee -a "$STATUS" || true
  else
    say "TRAINING DDP SKIP: need 2 free cards"
  fi
  say "stage training done"
}

# ---------- day6 comm (2 rank) ----------
comm_case() {  # comm_case CASE CARDS TAG
  local case=$1 cards=$2 tag=$3
  local d=$OUT/$tag
  local end=$(date -u -d "+2 hours" +%Y-%m-%dT%H:%M:%SZ)
  ( cd "$ROOT/base" && sudo -n env python3 run.py benchmark run --config "$CONFIG" --case "$case" \
      --physical-device-ids "$cards" --allow-candidate-runtime --privilege-command "sudo -n" \
      --reservation-end "$end" --reservation-reference "night-run" \
      --result-dir "$d" --timeout 600 --monitor on ) || true
  python3 - "$d/summary.json" <<'PY' | tee -a "$STATUS"
import json, sys
try:
    s = json.load(open(sys.argv[1]))
    print("COMM", sys.argv[1].split("/")[-2], {k: s.get(k) for k in ("status", "measurement_status", "correctness_status", "monitoring_status")})
except Exception as exc:
    print("COMM summary unreadable:", exc)
PY
}

stage_comm2() {
  say "stage comm-2 start"
  if ! wait_free 2 60; then say "COMM-2 SKIP: need 2 free cards"; return; fi
  local cards="${FREE[0]},${FREE[1]}"
  say "COMM-2 cards $cards"
  comm_case interconnect-MPI_intraserver:MLU590 "$cards" comm2-mpi
  comm_case interconnect-P2P_intraserver:MLU590 "$cards" comm2-p2p
  say "stage comm-2 done"
}

# ---------- toolkit ----------
stage_toolkit() {
  say "stage toolkit start"
  if ! wait_free 2 60; then say "TOOLKIT SKIP: need 2 free cards"; return; fi
  local cards="${FREE[0]},${FREE[1]}"
  local root=$OUT/toolkit-smoke
  say "TOOLKIT smoke cards $cards"
  ( cd "$ROOT/base" && sudo -n python3 run.py toolkit run --config "$CONFIG" --physical-device-ids "$cards" \
      --allow-candidate-runtime --privilege-command "sudo -n" --result-root "$root" --smoke ) || true
  # formal 2-card run: repeat 5 + minimum-seconds 15 (defaults); long.
  say "TOOLKIT formal cards $cards"
  ( cd "$ROOT/base" && sudo -n python3 run.py toolkit run --config "$CONFIG" --physical-device-ids "$cards" \
      --allow-candidate-runtime --privilege-command "sudo -n" \
      --repeat 5 --minimum-seconds 15 --compute-monitor on --data-movement-monitor on \
      --result-root "$OUT/toolkit-formal" --timeout 10800 ) || true
  local sum
  sum=$(ls -dt "$OUT"/toolkit-formal/*/ 2>/dev/null | head -1)
  if [ -n "$sum" ] && [ -f "$sum/summary.json" ]; then
    python3 - "$sum/summary.json" <<'PY' | tee -a "$STATUS"
import json, sys
try:
    s = json.load(open(sys.argv[1]))
    print("TOOLKIT formal", {k: s.get(k) for k in ("status", "measurement_status", "monitoring_status", "diagnosis_status")})
except Exception as exc:
    print("TOOLKIT summary unreadable:", exc)
PY
  fi
  say "stage toolkit done"
}

# ---------- operation matrix ----------
stage_operation() {
  say "stage operation start"
  if ! wait_free 1 60; then say "OPERATION SKIP: no free card"; return; fi
  local card=${FREE[0]}
  say "OPERATION matrix card $card (all cases, FP32+BF16, smoke)"
  ( cd "$ROOT" && sudo -n timeout 7200 python3 operation/run.py run --vendor cambricon --runtime-profile torch210-mlu \
      --device-ids "$card" --dtype FP32 BF16 --workload smoke --allow-candidate-runtime \
      > "$OUT/operation.log" 2>&1 ) || true
  local d
  d=$(grep -o 'Results: .*' "$OUT/operation.log" | awk '{print $2}' | tail -1)
  if [ -n "$d" ] && [ -f "$d/summary.json" ]; then
    python3 - "$d/summary.json" <<'PY' | tee -a "$STATUS"
import json, sys
try:
    s = json.load(open(sys.argv[1]))
    print("OPERATION", s.get("counts"), "run:", sys.argv[1].split("/")[-2])
except Exception as exc:
    print("OPERATION summary unreadable:", exc)
PY
  else
    tail -3 "$OUT/operation.log" | tee -a "$STATUS"
  fi
  say "stage operation done"
}

# ---------- inference ----------
stage_inference() {
  say "stage inference start"
  if ! wait_free 1 60; then say "INFERENCE SKIP: no free card"; return; fi
  local card=${FREE[0]}
  sudo -n mkdir -p "$OUT/inf-record"
  sudo -n docker run --rm --network none --device=/dev/cambricon_dev$card --device=/dev/cambricon_ctl --device=/dev/cambricon_gdr \
    -v "$ROOT:/w" -v "$OUT/inf-record:/out" --entrypoint bash "$IMAGE" -lc \
    "export MLU_VISIBLE_DEVICES=0; cd /w/inference && timeout 600 python3 run.py record --store /out --vendor cambricon --preset perf --timeout 300 -- python3 -c 'import torch, torch_mlu; a=torch.randn(256,256,device=\"mlu:0\"); b=a@a; torch.mlu.synchronize(); print(\"RECORD TARGET OK\")'" \
    2>&1 | tail -2 | tee -a "$STATUS" || true
  local d
  d=$(ls -dt "$OUT"/inf-record/runs/*/derived/*/summary.json 2>/dev/null | head -1)
  if [ -n "$d" ]; then
    python3 - "$d" <<'PY' | tee -a "$STATUS"
import json, sys
try:
    s = json.load(open(sys.argv[1]))
    fa = s.get("format_assessment", {})
    print("INFERENCE format_assessment:", fa.get("status"), "| failed:", [c["id"] for c in fa.get("conditions", []) if c.get("state") == "fail"])
except Exception as exc:
    print("INFERENCE summary unreadable:", exc)
PY
  fi
  say "stage inference done"
}

# ---------- dtype probe ----------
stage_dtype_probe() {
  say "stage dtype-probe start"
  if ! wait_free 1 30; then say "DTYPE-PROBE SKIP: no free card"; return; fi
  local card=${FREE[0]}
  sudo -n docker run --rm --network none --device=/dev/cambricon_dev$card --device=/dev/cambricon_ctl --device=/dev/cambricon_gdr \
    --entrypoint bash "$IMAGE" -lc 'python3 - <<PY
import torch, torch_mlu
torch.manual_seed(1)
ref = lambda a, b: a.double() @ b.double()
for name, dt, atol in (("FP16", torch.float16, 2e-3), ("BF16", torch.bfloat16, 8e-3), ("FP64", torch.float64, 1e-12), ("TF32", torch.float32, 8e-3)):
    try:
        a = torch.randn(64, 64, dtype=dt); b = torch.randn(64, 64, dtype=dt)
        out = (a.to("mlu:0") @ b.to("mlu:0")).cpu().double()
        err = (out - ref(a.float(), b.float())).abs().max().item()
        print("PROBE", name, "max_abs_err", round(err, 6), "tolerance", atol, "PASS" if err <= atol else "FAIL")
    except Exception as exc:
        print("PROBE", name, "ERROR", type(exc).__name__, str(exc)[:120])
try:
    a = torch.randint(-8, 9, (64, 64), dtype=torch.int8); b = torch.randint(-8, 9, (64, 64), dtype=torch.int8)
    out = (a.to("mlu:0") @ b.to("mlu:0")).cpu().double()
    err = (out - ref(a.double(), b.double())).abs().max().item()
    print("PROBE INT8 max_abs_err", err, "PASS" if err == 0 else "FAIL")
except Exception as exc:
    print("PROBE INT8 ERROR", type(exc).__name__, str(exc)[:120])
PY' 2>&1 | grep -E '^PROBE' | tee -a "$STATUS" || true
  say "stage dtype-probe done"
}

# ---------- 8-rank comm (only if all 8 free) ----------
stage_comm8() {
  say "stage comm-8 check"
  refresh_free
  if [ "${#FREE[@]}" -lt 8 ]; then say "COMM-8 SKIP: only ${#FREE[@]} free cards"; return; fi
  say "COMM-8 running on all 8 cards"
  comm_case interconnect-MPI_intraserver:MLU590 "0,1,2,3,4,5,6,7" comm8-mpi
  comm_case interconnect-P2P_intraserver:MLU590 "0,1,2,3,4,5,6,7" comm8-p2p
  say "stage comm-8 done"
}

cleanup_stale
stage_base
stage_training
stage_comm2
stage_toolkit
stage_operation
stage_inference
stage_dtype_probe
stage_comm8
say "=== night run finished $(date -u +%FT%TZ) out=$OUT"
