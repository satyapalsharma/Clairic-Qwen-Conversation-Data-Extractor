#!/usr/bin/env bash
# Production Single-File TableFree Inference Launcher (NVIDIA T4 16GB / L4 24GB / RTX 3090-4090 / A100)
# Runs `Clairic-Qwen4-35B-A3B-TableFree` (`ple_layer_ids = []` — ZERO 20B Engram sidecar shard,
# <1 GiB Host RAM, zero CPU-to-GPU PCIe PLE lookup overhead, standard llama-server flags only!).

set -euo pipefail

LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
if ! command -v "${LLAMA_SERVER_BIN}" >/dev/null 2>&1; then
  FOUND_SRV="$(find ./bin/llama_cpp -name llama-server -type f 2>/dev/null | head -n 1 || true)"
  if [[ -n "${FOUND_SRV}" ]]; then
    LLAMA_SERVER_BIN="${FOUND_SRV}"
    export LD_LIBRARY_PATH="$(dirname "${LLAMA_SERVER_BIN}"):${LD_LIBRARY_PATH:-}"
  fi
fi

MODEL_GGUF="${MODEL_GGUF:-./models/TableFree-Q3_K_S/Clairic-Qwen4-35B-A3B-TableFree-Q3_K_S.gguf}"
LORA_GGUF="${LORA_GGUF:-}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
PARALLEL_SLOTS="${PARALLEL_SLOTS:-6}"
CTX_SIZE="${CTX_SIZE:-16384}"
FLASH_ATTN="${FLASH_ATTN:-on}"

LORA_ARGS=()
if [[ -n "${LORA_GGUF}" ]]; then
  LORA_ARGS=(--lora "${LORA_GGUF}")
fi

echo "[Clairic-Qwen4 TableFree Single-File] Starting llama-server on ${HOST}:${PORT}"
echo "  Model GGUF       : ${MODEL_GGUF}"
echo "  20B N-gram Table : NONE (TableFree QAD backbone — <1 GiB Host RAM, 100% GPU execution)"
echo "  Parallel Slots   : ${PARALLEL_SLOTS} (shared transcript prefix via --cache-reuse 64)"

exec "${LLAMA_SERVER_BIN}" \
  --model "${MODEL_GGUF}" \
  "${LORA_ARGS[@]}" \
  -ngl 99 \
  --flash-attn "${FLASH_ATTN}" \
  --parallel "${PARALLEL_SLOTS}" \
  --cont-batching \
  --cache-reuse 64 \
  --ctx-size "${CTX_SIZE}" \
  --host "${HOST}" \
  --port "${PORT}"
