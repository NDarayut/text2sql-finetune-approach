#!/usr/bin/env bash
# Keep a GPU under a temperature ceiling without root: when it reaches HIGH,
# SIGSTOP every compute process on it (the GPU drains its queued kernels and
# idles); when it cools to LOW, SIGCONT them. Clients just wait -- vLLM request
# timeouts here are minutes, pauses are seconds.
#
# A hardware cap is better if you have root:
#   sudo nvidia-smi -i 1 -pl 200        # power limit, watts (until reboot)
#
#   GPU=1 HIGH=78 LOW=72 scripts/gpu_temp_guard.sh >> logs/gpu1_temp_guard.log 2>&1
set -uo pipefail
GPU="${GPU:-1}"
HIGH="${HIGH:-78}"
LOW="${LOW:-72}"
paused=""
log() { echo "[$(date +%H:%M:%S)] $*"; }
resume() { [ -n "$paused" ] && kill -CONT $paused 2>/dev/null; paused=""; }
trap 'resume; log "guard exiting, processes resumed"; exit 0' INT TERM

log "guard GPU $GPU: pause at >=${HIGH}C, resume at <=${LOW}C"
peak=0
while true; do
  t=$(nvidia-smi -i "$GPU" --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null || echo 0)
  [ "$t" -gt "$peak" ] && peak=$t && log "new peak ${peak}C"
  if [ -z "$paused" ] && [ "$t" -ge "$HIGH" ]; then
    paused=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$GPU" | tr '\n' ' ')
    if [ -n "${paused// }" ]; then
      kill -STOP $paused 2>/dev/null
      log "${t}C >= ${HIGH}C: paused pids $paused"
    else
      paused=""
    fi
  elif [ -n "$paused" ] && [ "$t" -le "$LOW" ]; then
    log "${t}C <= ${LOW}C: resumed pids $paused"
    resume
  fi
  sleep "${INTERVAL:-0.5}"
done
