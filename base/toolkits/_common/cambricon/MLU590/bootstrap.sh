#!/usr/bin/env bash
set -euo pipefail
# The locked image needs no vendor environment script (torch_mlu imports
# cleanly in the image environment, 2026-12-14 probe). Evidence files stay
# group/world writable so the non-privileged host executor can enrich
# manifest and metrics after the container exits. The context path comes
# from the host executor.
umask 0000
exec python3 /workspace/FlagPerf/base/toolkits/_common/cambricon/MLU590/evidence_runner.py \
    --context /run/flagperf/host-context.json \
    --output /workspace/FlagPerf/results/toolkit-evidence
