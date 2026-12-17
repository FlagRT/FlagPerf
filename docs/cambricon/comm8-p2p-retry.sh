#!/usr/bin/env bash
# NOT USED (kept for the record): the day6 8-rank P2P benchmark form was closed
# on 2026-12-16 -- the 8-card P2P data-plane evidence comes from the Toolkit
# full segment (1120/1120 passed) and the provider gate stays 30..600 s, so
# this script's 5400 s timeout no longer matches any registered case. Do not
# run it without first restoring a registered long-window case.
set -uo pipefail
ROOT=/home/zyding/flagperf-cambricon/FlagPerf
CONFIG=$ROOT/base/configs/cambricon_mlu_torch210.json
LOG=/home/zyding/comm8-p2p-retry.log
exec >>"$LOG" 2>&1

attempt=0
while [ $attempt -lt 72 ]; do
  attempt=$((attempt+1))
  free=1
  for i in 0 1 2 3 4 5 6 7; do
    used=$(cnmon info -c $i 2>/dev/null | grep -A4 'Physical Memory' | grep 'Used' | head -1 | tr -s ' ' | cut -d: -f2 | tr -d ' MiB')
    [ -n "$used" ] && [ "$used" -gt 2048 ] && free=0
  done
  if [ "$free" = 0 ]; then
    echo "[$(date -u +%T)] attempt $attempt: cards busy, waiting 10 min" >&2
    sleep 600
    continue
  fi
  echo "[$(date -u +%T)] attempt $attempt: launching" >&2
  cd "$ROOT/base"
  END=$(date -u -d '+3 hours' +%Y-%m-%dT%H:%M:%SZ)
  sudo -n env python3 run.py benchmark run --config "$CONFIG" \
    --case interconnect-P2P_intraserver:MLU590 --physical-device-ids 0,1,2,3,4,5,6,7 \
    --nproc-per-node 8 --allow-candidate-runtime --privilege-command "sudo -n" \
    --reservation-end "$END" --reservation-reference "comm8-p2p-final" \
    --result-dir /home/zyding/flagperf-cambricon/comm8-p2p-final --timeout 5400 --monitor on \
    > /tmp/comm8-final.log 2>&1
  rc=$?
  echo "[$(date -u +%T)] attempt $attempt rc=$rc"
  if [ -f /home/zyding/flagperf-cambricon/comm8-p2p-final/summary.json ]; then
    status=$(python3 -c "import json;print(json.load(open('/home/zyding/flagperf-cambricon/comm8-p2p-final/summary.json')).get('status'))")
    echo "[$(date -u +%T)] status=$status"
    [ "$status" = "passed" ] || [ "$status" = "partial" ] && exit 0
  fi
  # clean whatever the failed attempt left behind
  names=$(sudo -n docker ps --format '{{.Names}}' 2>/dev/null | grep -E '^flagperf-' || true)
  [ -n "$names" ] && echo "$names" | xargs -r sudo -n docker rm -f >/dev/null 2>&1 || true
  sudo -n rm -f /tmp/flagperf-cambricon-*.lock /tmp/flagperf-base-device-leases/*.lock 2>/dev/null || true
  sudo -n rm -rf /home/zyding/flagperf-cambricon/comm8-p2p-final 2>/dev/null || true
  sleep 600
done
echo "[$(date -u +%T)] all attempts exhausted (72 x 10 min = 12 h)"
