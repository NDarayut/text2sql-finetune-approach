#!/usr/bin/env bash
# Serves the orchestrator backbone (Qwen2.5-7B-Instruct, general-purpose --
# not the Coder variant) via vLLM's OpenAI-compatible server, pinned to GPU 0
# so GPU 1 stays free for the writer / training. Port 8001 to leave 8000 open
# for a writer server (scripts/serve_writer.sh, Phase 4) on the same host.
set -euo pipefail

# bf16 Qwen2.5-7B weights alone are ~15.2GB, leaving no headroom on a 16GB
# card for any KV cache -- so this serves the official AWQ int4 checkpoint
# instead (~5.5GB weights), consistent with the plan's quantized-local
# approach given the 2x16GB GPU hardware constraint. --enforce-eager skips
# torch.compile/CUDA-graph autotuning, whose transient memory spike would
# otherwise eat into the freed-up headroom.
# flashinfer's sampler JIT-compiles a CUDA kernel on first use, which needs
# the full CUDA toolkit (nvcc) -- not present on this machine (torch's
# bundled CUDA runtime is enough for everything else). Disabling it falls
# back to vLLM's default PyTorch-based sampler.
VLLM_USE_FLASHINFER_SAMPLER=0 \
CUDA_VISIBLE_DEVICES=0 uv run vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ \
  --port 8001 \
  --quantization awq \
  --gpu-memory-utilization 0.85 \
  --max-model-len 16384 \
  --enforce-eager \
  --served-model-name orchestrator
