#!/usr/bin/env bash
# Cambricon MLU590 full-validation batch (run on HWJ_0 from the repo root).
#
# Usage:
#   bash docs/cambricon/validation-batch.sh [--cards 4,5] [--shared] [--stages base,training,toolkit,operation,inference]
#
# --cards selects host physical card ids (0..7). Without --shared the script
# requires idle cards (preflight fails closed otherwise). --shared sets
# CAMBRICON_ALLOW_FOREIGN_OCCUPANCY=1 for the Base stages and passes
# --allow-shared-device to Operation; results stay valid for correctness but
# carry shared-host partial qualification. Toolkit always requires exclusive
# cards and records the failure honestly when the cards are occupied.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CONFIG=$ROOT/base/configs/cambricon_mlu_torch210.json
CARDS=${CARDS:-4,5}
SHARED=${SHARED:-0}
STAGES=${STAGES:-base,training,toolkit,operation,inference}
while [ $# -gt 0 ]; do
  case "$1" in
    --cards) CARDS=$2; shift 2 ;;
    --shared) SHARED=1; shift ;;
    --stages) STAGES=$2; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ $CARDS =~ ^[0-7](,[0-7])*$ && $SHARED =~ ^[01]$ ]] || exit 2
IFS=, read -ra cards <<< "$CARDS"
declare -A seen=()
for card in "${cards[@]}"; do
  [[ -z ${seen[$card]:-} ]] || { echo "duplicate physical card $card" >&2; exit 2; }
  seen[$card]=1
done
[[ $STAGES =~ ^(base|training|toolkit|operation|inference)(,(base|training|toolkit|operation|inference))*$ ]] || exit 2
FIRST=${cards[0]}
probe_flags=()
if [[ $SHARED == 1 ]]; then probe_flags+=(--shared); fi
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=$ROOT/base/result/validation-batch-$STAMP-$$
mkdir -p "$OUT"
echo "repo=$ROOT cards=$CARDS shared=$SHARED stages=$STAGES out=$OUT"

source "$ROOT/docs/cambricon/recovery.sh" || exit 1

batch_result() {
  local rc=0
  check_result "$@" || rc=$?
  record_result "$rc"
  if ((validation_rc == 1)); then exit 1; fi
}

run_base() {
  local rc=0
  local case=$1
  local dir=$OUT/base-${case%%:*}-card${FIRST}
  local end
  end=$(date -u -d "+2 hours" +%Y-%m-%dT%H:%M:%SZ)
  local shared_env="CAMBRICON_ALLOW_FOREIGN_OCCUPANCY=0"
  [ "$SHARED" = 1 ] && shared_env="CAMBRICON_ALLOW_FOREIGN_OCCUPANCY=1"
  ( cd "$ROOT/base" && sudo -n env $shared_env python3 run.py benchmark run \
      --config "$CONFIG" --case "$case" --physical-device-ids "$FIRST" \
      --allow-candidate-runtime --privilege-command "sudo -n" \
      --reservation-end "$end" --reservation-reference "validation-batch" \
      --result-dir "$dir" --timeout 600 --monitor on > "$OUT/base-${case%%:*}.log" 2>&1 ) || rc=$?
  batch_result "$rc" "$dir/summary.json"
}

run_training() {
  guarded_probe "$FIRST" "${probe_flags[@]}" --training-output /tmp/trainout-batch \
    "mkdir -p /tmp/trainout; cd /w && for task in '--task classification' '--task ctr --ctr-arch widedeep'; do echo == \$task; timeout 600 python3 training/run.py \$task --device mlu:0 --steps 3 --outputs /tmp/trainout/t-\$RANDOM 2>&1 | grep -viE 'warning|warn|deprecat' | tail -1; done" \
    > "$OUT/training.log" 2>&1 || exit 1
  tail -4 "$OUT/training.log"
}

run_toolkit() {
  local rc=0 dir=$ROOT/base/result/validation-batch-toolkit-$STAMP-$$
  ( cd "$ROOT/base" && sudo -n python3 run.py toolkit run --config "$CONFIG" \
      --physical-device-ids "$CARDS" --allow-candidate-runtime --privilege-command "sudo -n" \
      --result-root "$dir" --smoke > "$OUT/toolkit.log" 2>&1 ) || rc=$?
  local summaries=("$dir"/*/summary.json)
  ((${#summaries[@]} == 1)) || exit 1
  batch_result "$rc" "${summaries[0]}"
  tail -3 "$OUT/toolkit.log"
}

run_operation() {
  local rc=0 result shared_flag=""
  [ "$SHARED" = 1 ] && shared_flag="--allow-shared-device"
  # Operation's host visibility check needs full /proc access; run under sudo.
  ( cd "$ROOT" && sudo -n python3 operation/run.py run --vendor cambricon --runtime-profile torch210-mlu \
      --device-ids "$FIRST" --case abs --dtype FP32 --workload smoke \
      --allow-candidate-runtime $shared_flag > "$OUT/operation.log" 2>&1 ) || rc=$?
  result=$(sed -n 's/^Results: //p' "$OUT/operation.log" | tail -1)
  [[ -n "$result" ]] || exit 1
  batch_result "$rc" "$result/summary.json"
  tail -4 "$OUT/operation.log"
}

run_inference() {
  guarded_probe "$FIRST" "${probe_flags[@]}" \
    "python3 -c 'import torch, torch_mlu; a=torch.randn(64,64,device=\"mlu:0\"); torch.mlu.synchronize(); print(\"TARGET OK\")'" \
    > "$OUT/inference-target.log" 2>&1 || exit 1
  tail -2 "$OUT/inference-target.log"
  echo "inference record/import: run per docs/cambricon/validation.md §Inference"
}

for stage in ${STAGES//,/ }; do
  case "$stage" in
    base)      run_base computation-FP32:MLU590; run_base computation-BF16:MLU590 ;;
    training)  run_training ;;
    toolkit)   run_toolkit ;;
    operation) run_operation ;;
    inference) run_inference ;;
    *) echo "unknown stage: $stage" >&2; exit 2 ;;
  esac
done
echo "batch done: $OUT"
exit "$validation_rc"
