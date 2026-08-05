#!/usr/bin/env bash
# Serves the *fine-tuned* writer: the same AWQ base as scripts/serve_writer.sh
# plus the Phase 5 SFT LoRA adapter, exposed under the model name "writer" so
# the pipeline needs no client-side change (src/llm/client.py asks for "writer").
#
# Why adapter-on-AWQ rather than merging: the merged model is bf16 ~15GB, which
# does not fit a 16GB card alongside any KV cache -- the whole reason this
# project serves AWQ. Merging would force either a re-quantization pass (no
# autoawq installed, plus a calibration run) or tensor-parallel across both
# cards, which would leave no GPU for the orchestrator.
#
# Caveat worth knowing: the adapter was trained against an NF4-quantized base
# (QLoRA) and is served against an AWQ-quantized one. Both approximate the same
# bf16 weights, and serving LoRA over a differently-quantized base is standard
# practice, but it is not numerically identical to merging into bf16. If the
# post-training eval comes back suspiciously flat, re-check by merging to bf16
# and serving with tensor-parallel-size 2 (orchestrator off) before concluding
# the training itself didn't take.
set -euo pipefail

ADAPTER="${ADAPTER:-out/sft-adapter}"

if [ ! -f "$ADAPTER/adapter_config.json" ]; then
    echo "No adapter at $ADAPTER -- run training.sft.train first." >&2
    exit 1
fi

VLLM_USE_FLASHINFER_SAMPLER=0 \
CUDA_VISIBLE_DEVICES=1 uv run vllm serve Qwen/Qwen2.5-Coder-7B-Instruct-AWQ \
  --port 8000 \
  --quantization awq \
  --gpu-memory-utilization 0.85 \
  --max-model-len 16384 \
  --enforce-eager \
  --served-model-name writer-base \
  --enable-lora \
  --max-lora-rank 32 \
  --lora-modules "writer=${ADAPTER}"
