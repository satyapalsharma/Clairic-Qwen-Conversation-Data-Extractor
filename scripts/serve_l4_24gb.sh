#!/usr/bin/env bash
# Production Inference Launcher for NVIDIA L4 (24GB VRAM)
# Offloads Qwen4-35B-A3B's 20B Per-Layer N-gram (PLE / Engram) table to Host RAM via mmap
# while keeping all 40 Gated-DeltaNet/QSA + 35B MoE layers (4-bit GGUF ~19.2 GB) in L4 VRAM!
# Note: Vision `--mmproj` is deliberately omitted to save ~2 GB VRAM for text transcripts.

set -euo pipefail

LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
if ! command -v "${LLAMA_SERVER_BIN}" >/dev/null 2>&1; then
  FOUND_SRV="$(find ./bin/llama_cpp -name llama-server -type f 2>/dev/null | head -n 1 || true)"
  if [[ -n "${FOUND_SRV}" ]]; then
    LLAMA_SERVER_BIN="${FOUND_SRV}"
    export LD_LIBRARY_PATH="$(dirname "${LLAMA_SERVER_BIN}"):${LD_LIBRARY_PATH:-}"
  fi
fi
MODEL_GGUF="${MODEL_GGUF:-./models/Merged/Qwen4-35B-A3B-Clairic-Q3_K_S-00001-of-00002.gguf}"
LORA_GGUF="${LORA_GGUF:-}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
PARALLEL_SLOTS="${PARALLEL_SLOTS:-6}"
CTX_SIZE="${CTX_SIZE:-32768}"

LORA_ARGS=()
if [[ -n "${LORA_GGUF}" ]]; then
  LORA_ARGS=(--lora "${LORA_GGUF}")
fi

echo "[Clairic-Qwen4 L4-24GB] Starting llama-server on ${HOST}:${PORT}"
echo "  Model GGUF       : ${MODEL_GGUF}"
echo "  20B N-gram Table : Offloaded to Host RAM (-ot per_layer_token_embd=CPU --lazy-mode on)"
echo "  Parallel Slots   : ${PARALLEL_SLOTS} (shared transcript prefix via --cache-reuse 64)"

exec "${LLAMA_SERVER_BIN}" \
  --model "${MODEL_GGUF}" \
  "${LORA_ARGS[@]}" \
  --load-mode mmap \
  --lazy-mode on \
  -ot "per_layer_token_embd=CPU" \
  -ngl 99 \
  --flash-attn on \
  --parallel "${PARALLEL_SLOTS}" \
  --cont-batching \
  --cache-reuse 64 \
  --ctx-size "${CTX_SIZE}" \
  --host "${HOST}" \
  --port "${PORT}"
