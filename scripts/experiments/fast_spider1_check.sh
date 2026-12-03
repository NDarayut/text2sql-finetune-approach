#!/usr/bin/env bash
# Spider1 leg of fast_config_check.sh, rerun on its own (GPU1 power-capped).
# Expects Arctic on :8000; starts the BIRD+Spider1 reviser on GPU1:8001.
set -uo pipefail
cd "$(dirname "$0")/../.."
log() { echo "[$(date +%H:%M:%S)] $*"; }
(ADAPTER=out/sft-reviser-combined GPU=1 PORT=8001 setsid nohup scripts/serve_reviser_sft.sh \
  > logs/serve_reviser_combined_graphs.log 2>&1 &)
for _ in $(seq 1 120); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' localhost:8001/v1/models)" = 200 ] && break; sleep 5
done
log "combined reviser http $(curl -s -o /dev/null -w '%{http_code}' localhost:8001/v1/models)"
log "S1 start"
uv run python scripts/run_spider1_dev.py --run-name fast_spider1 --writer-model arctic \
  --writer-urls http://localhost:8000 --reviser-model reviser --reviser-urls http://localhost:8001 \
  --max-tokens 1536 --workers 16 > logs/fast_spider1.log 2>&1
log "S1 exit $?"
uv run python scripts/eval_spider1_official.py --run-name fast_spider1 > logs/fast_spider1_official.log 2>&1
log "S1 official exit $?"
log "CHECK DONE"
