#!/bin/bash
# BL-27 measurement sweep driver.
# Runs 7 reps x {fs=4, fs=16} x {steps=200, steps=2000} x {asymmetric, barrier} = 56 reps.
# Each rep is a fresh process invocation of bench_vs_nes_py_scratch.py.
# Before each rep, waits for the 1-min loadavg to settle under 5 (own recent CPU use
# included) so the gate's loadavg_1m < 8 requirement holds for every rep, not just the
# first in a condition -- fast conditions (steps=200) finish in ~1s and the 1-min
# average does not decay between back-to-back reps without an explicit wait.
set -euo pipefail

SCRATCH="/Volumes/backup 2026/agent-scratch/queue-C-2026-09-08/BL-27"
PY="/Users/stits/Documents/macos-emulation-and-training/.venv/bin/python"
SCRIPT="$SCRATCH/bench_vs_nes_py_scratch.py"
RECEIPTS="$SCRATCH/receipts"

wait_for_settle() {
  local waited=0
  while true; do
    la=$(sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}')
    ok=$(awk -v v="$la" 'BEGIN{print (v<5.0)?1:0}')
    if [ "$ok" = "1" ]; then
      echo "  settled loadavg_1m=$la after ${waited}s"
      return 0
    fi
    echo "  waiting for settle, loadavg_1m=$la (${waited}s elapsed)"
    sleep 10
    waited=$((waited + 10))
    if [ "$waited" -ge 300 ]; then
      echo "  WARN: gave up waiting after 300s, loadavg_1m=$la, proceeding anyway"
      return 0
    fi
  done
}

for fs in 4 16; do
  for steps in 200 2000; do
    for variant in asymmetric barrier; do
      cond="fs${fs}_steps${steps}_${variant}"
      mkdir -p "$RECEIPTS/$cond"
      for rep in 1 2 3 4 5 6 7; do
        out="$RECEIPTS/$cond/rep${rep}.json"
        if [ -f "$out" ]; then
          echo "SKIP (exists) $cond rep$rep"
          continue
        fi
        wait_for_settle
        la_before=$(sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}')
        echo "RUN $cond rep$rep loadavg_before=$la_before $(date +%H:%M:%S)"
        "$PY" "$SCRIPT" --variant "$variant" --steps "$steps" --frame-skip "$fs" \
          --num-workers 12 --out "$out" 2>>"$SCRATCH/sweep_stderr.log" 1>>"$SCRATCH/sweep_stdout.log"
        sleep 3
      done
    done
  done
done
echo "SWEEP COMPLETE $(date +%H:%M:%S)"
