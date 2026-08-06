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

VLLM_USE_FLASHINFER_SAMPLER=0 \
CUDA_VISIBLE_DEVICES=0 uv run vllm serve Qwen/Qwen2.5-Coder-7B-Instruct-AWQ \
  --port 8001 \
  --quantization awq \
  --gpu-memory-utilization 0.85 \
  --max-model-len 16384 \
  --enforce-eager \
  --served-model-name writer writer-base
