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

# CUDA graphs are ON by default (measured 2026-12-02, same 96 BIRD prompts,
# n=8, 12 clients: 1,226 -> 1,631 generated tok/s, +33%; p50 latency
# 24.8s -> 17.8s; scripts/experiments/writer_throughput.py). --enforce-eager
# was a workaround for a memory spike under an older, heavier serving setup;
# the AWQ writer's graphs cost ~0.5 GiB. EAGER=1 restores the old behaviour
# (e.g. to reproduce runs from before this change bit-for-bit).
GPU="${GPU:-1}"
PORT="${PORT:-8000}"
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
