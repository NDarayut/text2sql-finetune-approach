#!/usr/bin/env bash
# Serves Snowflake/Arctic-Text2SQL-R1-7B (GRPO'd Qwen2.5-Coder-7B-Instruct) as a
# drop-in writer, for comparing it against our own writer inside our harness.
#
# The checkpoint is BF16 (~15GB), which does not fit a 16GB card with any KV
# cache left. `--quantization fp8` quantizes weights to FP8 at load time
# (~8GB); the 4070 Ti SUPER (sm89) runs FP8 natively. That is a far smaller
# perturbation than the 4-bit AWQ our own writer is served at.
#
# 16384 context matches their eval (8K input + 8K output).
set -euo pipefail

GPU="${GPU:-0}"
PORT="${PORT:-8000}"

VLLM_USE_FLASHINFER_SAMPLER=0 \
CUDA_VISIBLE_DEVICES="$GPU" uv run vllm serve Snowflake/Arctic-Text2SQL-R1-7B \
  --port "$PORT" \
  --quantization fp8 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 16384 \
  --enforce-eager \
  --served-model-name arctic
