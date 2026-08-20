#!/usr/bin/env bash
# Serves the trained merge-reviser: Qwen2.5-Coder-3B-Instruct plus the SFT
# LoRA adapter from training/sft/train.py (see training/sft/build_reviser_dataset.py
# for the corpus and out/sft-reviser/ for the adapter).
#
# No AWQ here, unlike scripts/serve_writer_sft.sh: the writer needs 4-bit
# quantization because 7B bf16 doesn't leave headroom for KV cache on a 16GB
# card. A 3B in bf16 is ~6.2GB (see training/grpo/train.py's own note on this),
# so it fits comfortably in bf16 with room to spare -- no reason to pay
# quantization error for memory we don't need.
#
# Exposed as "reviser"; the base weights alone (no adapter argument) would
# leave "reviser" pointing at the same untrained model this adapter is meant
# to be compared against, so run the plain instruct weights under a different
# name (scripts/serve_reviser_base.sh) for that arm of the A/B instead.
set -euo pipefail

ADAPTER="${ADAPTER:-out/sft-reviser}"
PORT="${PORT:-8001}"
GPU="${GPU:-0}"

if [ ! -f "$ADAPTER/adapter_config.json" ]; then
    echo "No adapter at $ADAPTER -- run training.sft.train first." >&2
    exit 1
fi

VLLM_USE_FLASHINFER_SAMPLER=0 \
CUDA_VISIBLE_DEVICES="$GPU" uv run vllm serve Qwen/Qwen2.5-Coder-3B-Instruct \
  --port "$PORT" \
  --gpu-memory-utilization 0.85 \
  --max-model-len 16384 \
  --enforce-eager \
  --served-model-name reviser \
  --enable-lora \
  --max-lora-rank 32 \
  --lora-modules "reviser=${ADAPTER}"
