#!/usr/bin/env bash
# PR-readiness runner: waits for the overnight watcher to finish, then runs
# every remaining pre-PR verification on the shared host. Fully detached.
#
#   ssh HWJ_0 'setsid nohup bash /home/zyding/pr-readiness.sh > /dev/null 2>&1 < /dev/null &'
set -uo pipefail
op_flags=()
probe_flags=()
if [[ ${1:-} == --shared ]]; then
  op_flags=(--allow-shared-device)
  probe_flags=(--shared)
  shift
fi
if (($#)); then echo "Usage: bash $0 [--shared]" >&2; exit 2; fi

ROOT=/home/zyding/flagperf-cambricon/FlagPerf
CONFIG=$ROOT/base/configs/cambricon_mlu_torch210.json
IMAGE=cambricon-base/pytorch:v26.04.0-torch2.10.0-torchmlu1.32.2-ubuntu24.04-py312-202611
WATCH_STATUS=/home/zyding/flagperf-cambricon/watch-20261215T025429Z/STATUS.txt
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=/home/zyding/flagperf-cambricon/prready-$STAMP
mkdir -p "$OUT"
STATUS=$OUT/STATUS.txt
LOG=$OUT/readiness.log
exec >>"$LOG" 2>&1

say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$STATUS"; }
say "=== PR-readiness start $(date -u +%FT%TZ) out=$OUT"

# ---------- stage 0: wait for the overnight watcher ----------
say "WAIT for overnight watcher to finish (STATUS: $WATCH_STATUS)"
while ! grep -q "watcher finished" "$WATCH_STATUS" 2>/dev/null; do
  # bail out if the watcher process died without finishing
  pgrep -f "night-watch.sh" >/dev/null 2>&1 || {
    grep -q "watcher finished" "$WATCH_STATUS" 2>/dev/null && break
    say "WATCH process gone without finishing; continuing anyway"
    break
  }
  sleep 120
done
say "WATCH finished; watcher results:"
grep -E "^(TOOLKIT-8CARD|COMM8|FP16-REVERIFY|OPERATION-DAILY|  )" "$WATCH_STATUS" 2>/dev/null | tee -a "$STATUS" || true

source "$ROOT/docs/cambricon/recovery.sh" || exit 1

# pick a working card: prefer the lightest-occupied card (shared mode)
PICK_CARD() {
  local best="" best_used=999999 u
  for i in 0 1 2 3 4 5 6 7; do
    u=$(cnmon info -c "$i" 2>/dev/null | grep -A4 'Physical Memory' | grep 'Used' | head -1 | tr -s ' ' | cut -d: -f2 | tr -d ' MiB')
    [ -z "$u" ] && u=999999
    if [ "$u" -lt "$best_used" ]; then best_used=$u; best=$i; fi
  done
  echo "$best"
}

# ---------- stage 1: operation extras (custom op, diagnose/replay, profiling) ----------
say "STAGE op-extras start"
card=$(PICK_CARD)
[[ $card =~ ^[0-7]$ ]] || exit 1
say "OP-EXTRAS card $card shared=${#op_flags[@]}"
# 1a. custom operator extension
custom="$ROOT/operation/benchmarks/custom_scale_mlu"
mkdir "$custom" || exit 1
cat > "$custom/main.py" <<'EOF'
import torch


def execute(x):
    return torch.abs(x) * 2.0 + 1.0


def build_case(config, case_config):
    dtype = {'FP32': torch.float32, 'FP16': torch.float16, 'BF16': torch.bfloat16}
    m = case_config.Melements
    a = torch.randn(m, getattr(case_config, "ELEMENT_UNIT", 1024),
                    dtype=dtype[config.dataformat]).to(config.device)
    op2flops = lambda x: x * m * getattr(case_config, "ELEMENT_UNIT", 1024) * 2
    return execute, (a,), False, op2flops
EOF
cat > "$ROOT/operation/benchmarks/custom_scale_mlu/case_config.yaml" 2>/dev/null <<'EOF'
Melements: 1024
WARMUP: 100
ITERS: 50000
KERNELWARMUP: 10
KERNELITERS: 1000
EOF
( cd "$ROOT" && sudo -n timeout 600 python3 operation/run.py run --vendor cambricon --runtime-profile torch210-mlu \
    --device-ids "$card" --case custom_scale_mlu --dtype FP32 --workload smoke \
    --allow-candidate-runtime "${op_flags[@]}" > "$OUT/op-custom.log" 2>&1 ) || record_result "$?"
d=$(grep -o 'Results: .*' "$OUT/op-custom.log" | awk '{print $2}' | tail -1)
if [ -n "$d" ] && [ -f "$d/summary.json" ]; then
  python3 - "$d/summary.json" <<'PY' | tee -a "$STATUS"
import json, sys
try:
    s = json.load(open(sys.argv[1]))
    t = s["tasks"][0]
    c = t.get("correctness") or {}
    print("OP-CUSTOM", t.get("case"), t.get("status"), "| correctness:", c.get("status"),
          "| median_us:", (t.get("measurement") or {}).get("median_us"))
except Exception as exc:
    print("OP-CUSTOM unreadable:", exc)
PY
else
  tail -3 "$OUT/op-custom.log" | tee -a "$STATUS"
fi
# 1b. diagnose on the finished custom run (offline integrity + replay)
if [ -n "$d" ] && [ -f "$d/summary.json" ]; then
  task=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["tasks"][0]["directory"])' "$d/summary.json") || exit 1
  ( cd "$ROOT" && sudo -n timeout 900 python3 operation/run.py diagnose --source-task "$d/$task" \
      > "$OUT/op-diagnose.log" 2>&1 ) || record_result "$?"
  grep -E "diagnosis|verdict|status" "$OUT/op-diagnose.log" | tail -3 | tee -a "$STATUS" || true
  rid=$(python3 -c "import json;print(json.load(open('$d/summary.json'))['run_id'])" 2>/dev/null)
  if [ -n "$rid" ]; then
    ( cd "$ROOT" && sudo -n timeout 900 python3 operation/run.py diagnose --source-task "$d/$task" --replay "${op_flags[@]}" \
        > "$OUT/op-replay.log" 2>&1 ) || record_result "$?"
    grep -E "replay|status" "$OUT/op-replay.log" | tail -3 | tee -a "$STATUS" || true
  fi
fi

# Keep this run's case available through replay. Leave unexpected files intact.
rm -f "$custom/main.py" "$custom/case_config.yaml"
rmdir "$custom" || echo "retained extra files in $custom"

# 1c. profiling timeline and counters
( cd "$ROOT" && sudo -n timeout 600 python3 operation/run.py run --vendor cambricon --runtime-profile torch210-mlu \
    --device-ids "$card" --case abs --dtype FP32 --workload smoke --profiling timeline \
    --allow-candidate-runtime "${op_flags[@]}" > "$OUT/op-prof-timeline.log" 2>&1 ) || record_result "$?"
grep -E "not-supported|profiling" "$OUT/op-prof-timeline.log" | tail -2 | tee -a "$STATUS" || true
( cd "$ROOT" && sudo -n timeout 600 python3 operation/run.py run --vendor cambricon --runtime-profile torch210-mlu \
    --device-ids "$card" --case abs --dtype FP32 --workload smoke --profiling full \
    --allow-candidate-runtime "${op_flags[@]}" > "$OUT/op-prof-full.log" 2>&1 ) || record_result "$?"
grep -E "not-supported|profiling" "$OUT/op-prof-full.log" | tail -2 | tee -a "$STATUS" || true
say "STAGE op-extras done"

# ---------- stage 2: inference three-target e2e (record -> import) ----------
say "STAGE inf-targets start"
card=$(PICK_CARD)
[[ $card =~ ^[0-7]$ ]] || exit 1
# Target scripts as files: the docker bash -c nesting broke inline quoting
# ("invalid decimal literal" SyntaxError on the generate/embedding/rerank
# bodies — observed 2026-12-15), so each target is a mounted .py file.
TARGETS_DIR=$OUT/inf-target-scripts
mkdir -p "$TARGETS_DIR"
cat > "$TARGETS_DIR/generate.py" <<'PYEOF'
import torch, torch_mlu
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("/models/qwen2.5-0.5b-instruct")
model = AutoModelForCausalLM.from_pretrained("/models/qwen2.5-0.5b-instruct", dtype=torch.float32, attn_implementation="eager", local_files_only=True).to("mlu:0")
model.eval()
enc = tok("测试", return_tensors="pt").to("mlu:0")
with torch.no_grad():
    out = model.generate(**enc, max_new_tokens=4, do_sample=False)
torch.mlu.synchronize()
print("GEN OK", out.shape)
PYEOF
cat > "$TARGETS_DIR/embedding.py" <<'PYEOF'
import torch, torch_mlu
from transformers import AutoModel, AutoTokenizer
tok = AutoTokenizer.from_pretrained("/models/bge-small-zh-v1.5")
model = AutoModel.from_pretrained("/models/bge-small-zh-v1.5", dtype=torch.float32, attn_implementation="eager", local_files_only=True).to("mlu:0")
model.eval()
enc = tok(["北京是中国的首都", "今天天气很好"], return_tensors="pt", padding=True).to("mlu:0")
with torch.no_grad():
    out = model(**enc).last_hidden_state
mask = enc["attention_mask"].unsqueeze(-1)
vec = (out * mask).sum(1) / mask.sum(1)
torch.mlu.synchronize()
print("EMB OK", tuple(vec.shape))
PYEOF
cat > "$TARGETS_DIR/rerank.py" <<'PYEOF'
import torch, torch_mlu
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("/models/qwen3-reranker-0.6b")
model = AutoModelForCausalLM.from_pretrained("/models/qwen3-reranker-0.6b", dtype=torch.float32, attn_implementation="eager", local_files_only=True).to("mlu:0")
model.eval()
prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query. Answer \"Yes\" or \"No\".<|im_end|>\n<|im_start|>user\n"
suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
text = prefix + "Query: what is AI" + suffix
enc = tok(text, return_tensors="pt").to("mlu:0")
with torch.no_grad():
    logits = model(**enc).logits[0, -1, :]
torch.mlu.synchronize()
print("RERANK OK", float(logits.max()))
PYEOF

for name in generate embedding rerank; do
  guarded_probe "$card" "${probe_flags[@]}" --targets "$TARGETS_DIR" --models /home/zyding/models \
      --record-output "$OUT/inf-$name" \
      "cd /w && timeout 600 python3 inference/run.py record --store /out --vendor cambricon --preset perf --timeout 300 -- python3 /targets/$name.py" \
      > "$OUT/inf-$name.log" 2>&1 || record_result 1
  python3 - "$OUT/inf-$name.log" <<'PYIN' | tee -a "$STATUS"
import json, re, sys
text = open(sys.argv[1]).read()
m = re.search(r'\{"schema": "plan-b-import/1".*\}', text)
if m:
    s = json.loads(m.group(0))
    name = sys.argv[1].split("/")[-1].replace("inf-", "").replace(".log", "")
    print("INF-" + name, "status:", s.get("status"), "| import_completion:", s.get("import_completion"),
          "| format_applicability:", s.get("format_applicability"))
else:
    print("INF-" + sys.argv[1].split("/")[-1].replace("inf-", "").replace(".log", ""), "FAILED; tail:", text[-200:])
PYIN
done


# ---------- stage 3: unittest suites in the container (py3.12) ----------
say "STAGE unittest start"
sudo -n docker run --rm --network none -v "$ROOT:/w:ro" --entrypoint bash "$IMAGE" -lc \
  "set -o pipefail; cd /w && python3 -B -m unittest base.tests.test_biren_vendor base.tests.test_biren_toolkit 2>&1 | tail -2 && python3 -B -m unittest operation.tests.test_biren_operation 2>&1 | tail -2" \
  > "$OUT/unittest.log" 2>&1 || record_result 1
tail -4 "$OUT/unittest.log" | tee -a "$STATUS"
say "STAGE unittest done"

say "=== PR-readiness finished $(date -u +%FT%TZ) out=$OUT"
exit "$validation_rc"
