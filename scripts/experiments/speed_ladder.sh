#!/usr/bin/env bash
# Speed ladder: one change at a time on the first 200 BIRD dev questions,
# Arctic writer (GPU0:8000) + BIRD reviser (GPU1:8001), 8 workers each.
#   A  eager servers, max_tokens 4096, n=8           (the measured baseline)
#   B  eager servers, max_tokens 1536
#   C  CUDA-graph servers, max_tokens 1536
#   D  CUDA-graph servers, max_tokens 1536, adaptive k=4
# Accuracy on 200 questions is not the test here -- wall time is. Accuracy is
# checked afterwards on full benchmarks.
set -uo pipefail
cd "$(dirname "$0")/../.."
log() { echo "[$(date +%H:%M:%S)] $*"; }
LIMIT="${LIMIT:-200}"

stop_gpu() {  # kill the server on GPU $1 (front-end too), wait until GPU and port are free
  local port=$((8000 + $1))
  pkill -f "[v]llm serve .*--port $port" 2>/dev/null
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1"); do kill "$pid" 2>/dev/null; done
  for _ in $(seq 1 60); do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1")" -lt 1000 ] \
      && [ "$(curl -s -o /dev/null -w '%{http_code}' "localhost:$port/v1/models")" = 000 ] && return 0; sleep 2
  done
  log "GPU $1 did not free"; return 1
}
wait_up() {  # port
  for _ in $(seq 1 120); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' "localhost:$1/v1/models")" = 200 ] && return 0; sleep 5
  done
  log "port $1 never came up"; return 1
}
serve() {  # eager(0/1)
  stop_gpu 0; stop_gpu 1
  (EAGER="$1" GPU=0 PORT=8000 setsid nohup scripts/serve_arctic.sh > "logs/serve_arctic_eager$1.log" 2>&1 &)
  (EAGER="$1" ADAPTER=out/sft-reviser GPU=1 PORT=8001 setsid nohup scripts/serve_reviser_sft.sh \
     > "logs/serve_reviser_bird_eager$1.log" 2>&1 &)
  wait_up 8000 && wait_up 8001 && log "servers up (eager=$1)"
}
bench() {  # name max_tokens adaptive_k [workers]
  log "bench $1 start"
  uv run python scripts/run_bird_dev.py --run-name "speed_$1" --limit "$LIMIT" --no-resume \
    --writer-model arctic --writer-urls http://localhost:8000 \
    --reviser-model reviser --reviser-urls http://localhost:8001 \
    --max-tokens "$2" --adaptive-k "$3" --workers "${4:-8}" > "logs/speed_$1.log" 2>&1
  log "bench $1 exit $? $(python3 -c "import json;s=json.load(open('eval/results/speed_$1/summary.json'));print(f\"EX={s['execution_accuracy']:.3f} wall={s['elapsed_seconds']:.0f}s lat={s['avg_latency_seconds']:.1f}s\")")"
}

case "${STAGE:-all}" in
  all)
    serve 1; bench A 4096 0; bench B 1536 0
    serve 0; bench C 1536 0; bench D 1536 4 ;;
  rerun)  # A/B again on eager servers, then 16-worker variants on CUDA graphs
    serve 1; bench A 4096 0; bench B 1536 0
    serve 0; bench E 1536 0 16; bench F 1536 4 16 ;;
esac
log "LADDER DONE"
