#!/usr/bin/env bash
# Starts the default serving stack and waits until both servers answer:
#   Arctic-Text2SQL-R1-7B writer  GPU0 :8000  "arctic"
#   Qwen2.5-Coder-3B + LoRA       GPU1 :8001  "reviser"
# Both with CUDA graphs (EAGER=1 to disable). The runners' defaults match this
# stack, so afterwards e.g. `uv run python scripts/run_bird_dev.py` needs no flags.
#
# The reviser adapter depends on the benchmark (no single adapter wins both):
#   BENCH=bird | spider2 (default)  -> out/sft-reviser           (BIRD-train only)
#   BENCH=spider1                   -> out/sft-reviser-combined  (BIRD+Spider1)
# ADAPTER=<dir> overrides.
#
# GPU1 spikes past 80C under load at its stock 285 W limit; cap it first:
#   sudo nvidia-smi -i 1 -pl 200
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

case "${BENCH:-bird}" in
  bird|spider2) DEFAULT_ADAPTER=out/sft-reviser ;;
  spider1)      DEFAULT_ADAPTER=out/sft-reviser-combined ;;
  *) echo "BENCH must be bird, spider2 or spider1" >&2; exit 1 ;;
esac
ADAPTER="${ADAPTER:-$DEFAULT_ADAPTER}"

limit=$(nvidia-smi -i 1 --query-gpu=enforced.power.limit --format=csv,noheader,nounits | cut -d. -f1)
[ "$limit" -gt 200 ] && echo "WARNING: GPU1 power limit is ${limit} W; run: sudo nvidia-smi -i 1 -pl 200" >&2

up() { [ "$(curl -s -o /dev/null -w '%{http_code}' "localhost:$1/v1/models")" = 200 ]; }
for port in 8000 8001; do
  up "$port" && { echo "port $port already serving; stop it first" >&2; exit 1; }
done

(GPU=0 PORT=8000 setsid nohup scripts/serve_arctic.sh > logs/serve_arctic.log 2>&1 &)
(GPU=1 PORT=8001 ADAPTER="$ADAPTER" setsid nohup scripts/serve_reviser_sft.sh \
  > logs/serve_reviser.log 2>&1 &)
echo "starting arctic (GPU0:8000) and reviser $ADAPTER (GPU1:8001)..."
for _ in $(seq 1 120); do
  up 8000 && up 8001 && { echo "stack up"; exit 0; }
  sleep 5
done
echo "stack did not come up in 10 min; see logs/serve_arctic.log, logs/serve_reviser.log" >&2
exit 1
