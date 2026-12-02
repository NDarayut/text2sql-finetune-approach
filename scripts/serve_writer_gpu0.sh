#!/usr/bin/env bash
# Second writer replica, on GPU 0. Identical weights to scripts/serve_writer.sh
# (GPU 1, port 8000) -- this is a replica for throughput, not a shard.
#
# Two replicas rather than one tensor-parallel server across both cards: the
# benchmark is 1,534 independent questions, so we are throughput-bound, not
# latency-bound. Tensor parallelism makes a single request faster at the cost of
# cross-GPU traffic; replicas make N requests faster, which is the thing we
# actually want. Run the benchmark with:
#
#   --writer-urls http://localhost:8000,http://localhost:8001
#
# GPU 0 was freed when the H-V orchestrator was retired in the 2026-08-06
# consolidation; before that it served the orchestrator backbone.
set -euo pipefail

# CUDA graphs are ON by default (measured 2026-12-02, same 96 BIRD prompts,
# n=8, 12 clients: 1,226 -> 1,631 generated tok/s, +33%; p50 latency
# 24.8s -> 17.8s; scripts/experiments/writer_throughput.py). --enforce-eager
# was a workaround for a memory spike under an older, heavier serving setup;
# the AWQ writer's graphs cost ~0.5 GiB. EAGER=1 restores the old behaviour
# (e.g. to reproduce runs from before this change bit-for-bit).
GPU="${GPU:-0}"
PORT="${PORT:-8001}"
EAGER_FLAG=""
[ "${EAGER:-0}" = "1" ] && EAGER_FLAG="--enforce-eager"

VLLM_USE_FLASHINFER_SAMPLER=0 \
CUDA_VISIBLE_DEVICES="$GPU" uv run vllm serve Qwen/Qwen2.5-Coder-7B-Instruct-AWQ \
  --port "$PORT" \
  --quantization awq \
  --gpu-memory-utilization 0.85 \
  --max-model-len 16384 \
  $EAGER_FLAG \
  --served-model-name writer writer-base
