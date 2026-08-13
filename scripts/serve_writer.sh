#!/usr/bin/env bash
# Serves the writer backbone (Qwen2.5-Coder-7B-Instruct) via vLLM on GPU 1.
#
# GPU 0 used to serve the H-V orchestrator; that model was retired with the
# 2026-08-06 consolidation and is no longer needed, so GPU 0 is free.
#
# AWQ/eager/flashinfer workarounds -- see docs/experiments.md Phase 3: bf16 7B
# weights leave no KV-cache headroom on a 16GB card, and this machine has no
# CUDA toolkit for flashinfer's JIT-compiled sampler.
#
# Exposed under BOTH names so --writer-model works either way. These are the raw
# instruct weights: with no adapter loaded, `writer` and `writer-base` are the
# same model. Use scripts/serve_writer_sft.sh when you want them to differ.
set -euo pipefail

VLLM_USE_FLASHINFER_SAMPLER=0 \
CUDA_VISIBLE_DEVICES=1 uv run vllm serve Qwen/Qwen2.5-Coder-7B-Instruct-AWQ \
  --port 8000 \
  --quantization awq \
  --gpu-memory-utilization 0.85 \
  --max-model-len 16384 \
  --enforce-eager \
  --served-model-name writer writer-base
