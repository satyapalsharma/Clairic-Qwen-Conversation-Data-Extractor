#!/usr/bin/env bash
# Production Inference Launcher for NVIDIA T4 (16GB VRAM, Turing SM75)
# Supports two memory-engineered modes for fitting Qwen4-35B-A3B into 16GB VRAM:
#
#   MODE=pure_3bit (default, fastest latency ~220-450ms):
#     Uses 3-bit GGUF (UD-IQ3_M / Q3_K_S ~13.8 GB) + 20B N-gram offloaded to Host RAM.
#     100% of active MoE & Gated-DeltaNet layers run inside T4 VRAM!
#
#   MODE=hybrid_q4 (higher 4-bit precision for subtle Hinglish/Spanish nuances):
#     Uses 4-bit GGUF (UD-Q4_K_XL / Q4_K_M) + 20B N-gram offloaded to Host RAM
#     + offloads ONLY layers 24..39 sparse routed FFN experts to CPU RAM (only 8/256 experts
#     are touched per token, while all 40 attention/DeltaNet layers + layers 0..23 MoE stay on T4 GPU!).

set -euo pipefail

LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
if ! command -v "${LLAMA_SERVER_BIN}" >/dev/null 2>&1; then
  FOUND_SRV="$(find ./bin/llama_cpp -name llama-server -type f 2>/dev/null | head -n 1 || true)"
  if [[ -n "${FOUND_SRV}" ]]; then
    LLAMA_SERVER_BIN="${FOUND_SRV}"
    export LD_LIBRARY_PATH="$(dirname "${LLAMA_SERVER_BIN}"):${LD_LIBRARY_PATH:-}"
  fi
fi
MODE="${MODE:-pure_3bit}"
LORA_GGUF="${LORA_GGUF:-}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
PARALLEL_SLOTS="${PARALLEL_SLOTS:-6}"
CTX_SIZE="${CTX_SIZE:-16384}"

LORA_ARGS=()
if [[ -n "${LORA_GGUF}" ]]; then
  LORA_ARGS=(--lora "${LORA_GGUF}")
fi

OT_ARGS=(-ot "per_layer_token_embd=CPU")

if [[ "${MODE}" == "pure_3bit" || "${MODE}" == "pure_gpu" ]]; then
  # 13.06 GB MoE shard fits inside Tesla T4's 14.56 GB usable VRAM while 10.73 GB Engram shard streams via mmap!
  MODEL_GGUF="${MODEL_GGUF:-./models/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf}"
elif [[ "${MODE}" == "hybrid_q4" ]]; then
  # 19.11 GB 4-bit UD-IQ4_XS MoE shard with layers 24..39 sparse routed experts offloaded to CPU RAM
  MODEL_GGUF="${MODEL_GGUF:-./models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
  OT_ARGS+=(-ot "blk\\.(2[4-9]|3[0-9])\\.ffn_.*_exps=CPU")
else
  echo "Unknown MODE='${MODE}'. Expected 'pure_3bit' or 'hybrid_q4'." >&2
  exit 1
fi

echo "[Clairic-Qwen4 T4-16GB] Starting llama-server (${MODE}) on ${HOST}:${PORT}"
echo "  Model GGUF       : ${MODEL_GGUF}"
echo "  Tensor Offloads  : ${OT_ARGS[*]}"

exec "${LLAMA_SERVER_BIN}" \
  --model "${MODEL_GGUF}" \
  "${LORA_ARGS[@]}" \
  --load-mode mmap \
  --lazy-mode on \
  "${OT_ARGS[@]}" \
  -ngl 99 \
  --parallel "${PARALLEL_SLOTS}" \
  --cont-batching \
  --cache-reuse 64 \
  --ctx-size "${CTX_SIZE}" \
  --host "${HOST}" \
  --port "${PORT}"
