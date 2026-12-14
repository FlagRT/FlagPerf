#!/usr/bin/env bash
set -euo pipefail
# The vendor environment script references undefined variables and terminates
# the shell under nounset (BR_0 evidence, docs/biren/validation.md), so it is
# sourced with nounset disabled; the runner itself runs with the default shell
# state. CTX args come from the host executor.
set +u
source /usr/local/birensupa/sdk/latest/scripts/brsw_set_env.sh >/dev/null 2>&1 || true
set -u
# Evidence files stay group/world writable so the non-privileged host executor
# can enrich manifest and metrics after the container exits.
umask 0000
exec python3 /workspace/FlagPerf/base/toolkits/_common/biren/BR166/evidence_runner.py \
    --context /run/flagperf/host-context.json \
    --output /workspace/FlagPerf/results/toolkit-evidence
