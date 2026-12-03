#!/usr/bin/env bash
# Serves Snowflake/Arctic-Text2SQL-R1-7B (GRPO'd Qwen2.5-Coder-7B-Instruct), the
# pipeline's writer. scripts/serve_stack.sh starts it together with the reviser.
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

# CUDA graphs by default (measured 1.33x writer throughput vs eager for
# ~0.5 GiB); EAGER=1 restores --enforce-eager.
EAGER_FLAG=""
[ "${EAGER:-0}" = "1" ] && EAGER_FLAG="--enforce-eager"

# SPEC=ngram: prompt-lookup speculative decoding. Off by default: measured
# 22.7% draft acceptance and HALF the throughput (635 vs 1,213 tok/s, 8
# workers x n=8) -- with 64 sequences in flight the GPU is already compute-
# bound, so verifying drafts costs more than it saves. Kept for low-load use.
SPEC_ARGS=()
[ "${SPEC:-}" = "ngram" ] && SPEC_ARGS=(--speculative-config \
  '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4,"prompt_lookup_min":2}')

VLLM_USE_FLASHINFER_SAMPLER=0 \
CUDA_VISIBLE_DEVICES="$GPU" uv run vllm serve Snowflake/Arctic-Text2SQL-R1-7B \
  --port "$PORT" \
  --quantization fp8 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 16384 \
  ${EAGER_FLAG} \
  "${SPEC_ARGS[@]}" \
  --served-model-name arctic
