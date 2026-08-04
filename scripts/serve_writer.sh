#!/usr/bin/env bash
# Serves the writer backbone (Qwen2.5-Coder-7B-Instruct) via vLLM, pinned to
# GPU 1 so it can run alongside the orchestrator (scripts/serve_orchestrator.sh,
# GPU 0). Same AWQ/eager/flashinfer workarounds as the orchestrator server --
# see docs/experiments.md Phase 3 for why: bf16 7B weights don't leave any
# KV-cache headroom on a 16GB card, and this machine has no CUDA toolkit for
# flashinfer's JIT-compiled sampler.
set -euo pipefail

VLLM_USE_FLASHINFER_SAMPLER=0 \
CUDA_VISIBLE_DEVICES=1 uv run vllm serve Qwen/Qwen2.5-Coder-7B-Instruct-AWQ \
  --port 8000 \
  --quantization awq \
  --gpu-memory-utilization 0.85 \
  --max-model-len 16384 \
  --enforce-eager \
  --served-model-name writer
