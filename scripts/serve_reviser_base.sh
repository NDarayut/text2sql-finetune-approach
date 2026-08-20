#!/usr/bin/env bash
# The untrained reviser: same weights as scripts/serve_reviser_sft.sh minus the
# adapter. Not part of the primary A/B (that compares against
# eval/results/devfull_csc/, where the 7B writer served both roles) -- this is
# for a follow-up three-way read if the primary result needs decomposing into
# "does a dedicated 3B reviser help at all" vs "does training it help".
set -euo pipefail

PORT="${PORT:-8001}"
GPU="${GPU:-0}"

VLLM_USE_FLASHINFER_SAMPLER=0 \
CUDA_VISIBLE_DEVICES="$GPU" uv run vllm serve Qwen/Qwen2.5-Coder-3B-Instruct \
  --port "$PORT" \
  --gpu-memory-utilization 0.85 \
  --max-model-len 16384 \
  --enforce-eager \
  --served-model-name reviser reviser-base
