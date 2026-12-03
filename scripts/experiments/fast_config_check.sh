#!/usr/bin/env bash
# Accuracy check for the faster serving config (CUDA graphs + max_tokens 1536,
# 16 workers) against the Arctic runs at eager + 4096 tokens:
#   BIRD dev          vs arctic_swap_full     (BIRD reviser)
#   Spider2-Lite      vs arctic_spider2_lite  (BIRD reviser)
#   Spider1 dev       vs arctic_spider1_full  (BIRD+Spider1 reviser)
# Expects Arctic on :8000 and the BIRD reviser on :8001, both with CUDA graphs.
set -uo pipefail
cd "$(dirname "$0")/../.."
log() { echo "[$(date +%H:%M:%S)] $*"; }
COMMON=(--writer-model arctic --writer-urls http://localhost:8000
        --reviser-model reviser --reviser-urls http://localhost:8001 --max-tokens 1536)

log "BIRD start"
uv run python scripts/run_bird_dev.py --run-name fast_bird "${COMMON[@]}" --workers 16 > logs/fast_bird.log 2>&1
log "BIRD exit $?"

log "S2 start"
uv run python scripts/run_spider2_lite_local.py --run-name fast_spider2_lite "${COMMON[@]}" --workers 16 \
  > logs/fast_spider2_lite.log 2>&1
log "S2 exit $?"
timeout 3600 uv run python scripts/eval_spider2_lite_local.py --run-name fast_spider2_lite \
  > logs/fast_spider2_official.log 2>&1
log "S2 official exit $?"

log "swap reviser -> out/sft-reviser-combined"
pkill -f "[v]llm serve Qwen/Qwen2.5-Coder-3B" 2>/dev/null
for _ in $(seq 1 90); do
  [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)" -lt 1000 ] \
    && [ "$(curl -s -o /dev/null -w '%{http_code}' localhost:8001/v1/models)" = 000 ] && break; sleep 2
done
(ADAPTER=out/sft-reviser-combined GPU=1 PORT=8001 setsid nohup scripts/serve_reviser_sft.sh \
  > logs/serve_reviser_combined_graphs.log 2>&1 &)
for _ in $(seq 1 120); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' localhost:8001/v1/models)" = 200 ] && break; sleep 5
done
log "combined reviser http $(curl -s -o /dev/null -w '%{http_code}' localhost:8001/v1/models)"

log "S1 start"
uv run python scripts/run_spider1_dev.py --run-name fast_spider1 "${COMMON[@]}" --workers 16 > logs/fast_spider1.log 2>&1
log "S1 exit $?"
uv run python scripts/eval_spider1_official.py --run-name fast_spider1 > logs/fast_spider1_official.log 2>&1
log "S1 official exit $?"
log "CHECK DONE"
