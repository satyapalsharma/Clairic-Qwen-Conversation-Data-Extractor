#!/usr/bin/env bash
# Merges the trained Clairic-Qwen4 LoRA GGUF (`Qwen4-35B-A3B-GGUF-lora-f16.gguf`)
# directly into the base `Qwen4-35B-A3B` GGUF checkpoint and requantizes back to
# compact 3-bit / 4-bit (`Q3_K_S`, `Q4_K_S`, or `IQ3_XXS`) so `llama-server` runs on
# 16GB-24GB GPUs with ZERO runtime `--lora` kernel overhead!
#
# Handles three real-world `llama.cpp` + `Qwen4-35B-A3B` nuances automatically:
#   1. Patches `export-lora.cpp`'s `LLM_KV_SPLIT_COUNT` guard so LoRA merges directly into
#      Shard 1 (`00001-of-00002.gguf`) without copying the 10.73 GB Shard 2 Engram table.
#   2. Keeps `blk.40.*` (Qwen4's MTP draft head, which has no imatrix entries) in `q4_K` via
#      `--tensor-type "blk\\.40\\..*=q4_K"` so `--imatrix` quantizations never bail out.
#   3. Defaults to `Q3_K_S` (~15.5 GB Shard 1, 10x faster quantization than IQ3_XXS, fits L4 & T4)
#      and preserves the original `IQ4_NL` 20B Engram Shard 2!

set -euo pipefail

BASE_SHARD1="${BASE_SHARD1:-./models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}"
BASE_SHARD2="${BASE_SHARD2:-${BASE_SHARD1%-00001-of-00002.gguf}-00002-of-00002.gguf}"
LORA_GGUF="${LORA_GGUF:-./artifacts/qwen4_35b_a3b_clairic/lora_gguf/Qwen4-35B-A3B-GGUF-lora-f16.gguf}"
IMATRIX_FILE="${IMATRIX_FILE:-./models/imatrix_unsloth.gguf_file}"
TARGET_QUANT="${TARGET_QUANT:-Q3_K_S}"
OUT_DIR="${OUT_DIR:-./models/Merged}"
OUT_PREFIX="${OUT_PREFIX:-${OUT_DIR}/Qwen4-35B-A3B-Clairic-${TARGET_QUANT}}"
THREADS="${THREADS:-$(nproc)}"
BIN_DIR="${BIN_DIR:-./bin/llama_cpp}"
BUILD_DIR="${BUILD_DIR:-./build_llama_cpp}"

mkdir -p "${BIN_DIR}" "${OUT_DIR}"

# 1. Ensure prebuilt `unslothai/llama.cpp` binaries (`llama-quantize`, `llama-server`) exist
QUANT_BIN="${QUANT_BIN:-}"
if [[ -z "${QUANT_BIN}" || ! -x "${QUANT_BIN}" ]]; then
  QUANT_BIN="$(find "${BIN_DIR}" -name llama-quantize -type f 2>/dev/null | head -n 1 || true)"
  if [[ -z "${QUANT_BIN}" ]]; then
    echo "[Prebuilt] Downloading official unslothai/llama.cpp CUDA binaries..."
    TAG="${UNSLOTH_LLAMACPP_TAG:-b13171-mix-fb9792b}"
    FLAVOR="${UNSLOTH_LLAMACPP_FLAVOR:-linux-x64-cuda12-portable}"
    if command -v nvcc >/dev/null 2>&1 && nvcc --version | grep -q "release 13"; then
      FLAVOR="linux-x64-cuda13-portable"
    fi
    URL="https://github.com/unslothai/llama.cpp/releases/download/${TAG}/app-${TAG}-${FLAVOR}.tar.gz"
    curl -fL "${URL}" -o /tmp/unsloth_llamacpp.tar.gz
    tar -xzf /tmp/unsloth_llamacpp.tar.gz -C "${BIN_DIR}"
    rm -f /tmp/unsloth_llamacpp.tar.gz
    QUANT_BIN="$(find "${BIN_DIR}" -name llama-quantize -type f | head -n 1)"
  fi
fi

# 2. Build split-shard-enabled `llama-export-lora` (CPU-only, ~25s)
EXPORT_BIN="${EXPORT_BIN:-}"
if [[ -z "${EXPORT_BIN}" || ! -x "${EXPORT_BIN}" ]]; then
  if [[ ! -d "${BUILD_DIR}" ]]; then
    git clone --depth 1 https://github.com/unslothai/llama.cpp.git "${BUILD_DIR}"
  fi
  python3 -c "
from pathlib import Path
p = Path('${BUILD_DIR}/tools/export-lora/export-lora.cpp')
txt = p.read_text()
old = 'if (gguf_find_key(base_model.ctx_gguf, LLM_KV_SPLIT_COUNT) >= 0) {'
if old in txt and 'false &&' not in txt:
    p.write_text(txt.replace(old, 'if (false && gguf_find_key(base_model.ctx_gguf, LLM_KV_SPLIT_COUNT) >= 0) {'))
"
  cmake -S "${BUILD_DIR}" -B "${BUILD_DIR}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=OFF \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_SERVER=OFF
  cmake --build "${BUILD_DIR}/build" --config Release --target llama-export-lora -j "${THREADS}"
  EXPORT_BIN="${BUILD_DIR}/build/bin/llama-export-lora"
fi

export LD_LIBRARY_PATH="$(dirname "${EXPORT_BIN}"):$(dirname "${QUANT_BIN}"):${LD_LIBRARY_PATH:-}"

TMP_F16_DIR="${OUT_DIR}/_tmp_f16"
mkdir -p "${TMP_F16_DIR}"
TMP_F16_SHARD1="${TMP_F16_DIR}/f16-00001-of-00002.gguf"
TMP_F16_SHARD2="${TMP_F16_DIR}/f16-00002-of-00002.gguf"

if [[ -s "${TMP_F16_SHARD1}" ]]; then
  echo "[Step 1/3] Reusing existing merged F16 Shard 1 (${TMP_F16_SHARD1})..."
else
  echo "[Step 1/3] Merging LoRA into Shard 1 (F16 intermediate)..."
  "${EXPORT_BIN}" \
    -m "${BASE_SHARD1}" \
    --lora "${LORA_GGUF}" \
    -o "${TMP_F16_SHARD1}" \
    -t "${THREADS}"
fi

ln -sf "$(realpath "${BASE_SHARD2}")" "${TMP_F16_SHARD2}"

IMATRIX_ARGS=()
if [[ -f "${IMATRIX_FILE}" ]]; then
  IMATRIX_ARGS=(--imatrix "${IMATRIX_FILE}")
fi

echo "[Step 2/3] Requantizing merged F16 model to ${TARGET_QUANT} (--keep-split, blk.40=q4_K)..."
"${QUANT_BIN}" \
  --allow-requantize \
  --keep-split \
  --tensor-type "blk\\.40\\..*=q4_K" \
  "${IMATRIX_ARGS[@]}" \
  "${TMP_F16_SHARD1}" \
  "${OUT_PREFIX}.gguf" \
  "${TARGET_QUANT}" \
  "${THREADS}"

rm -rf "${TMP_F16_DIR}"

# Step 3/3: Preserve original IQ4_NL 20B Engram Shard 2
OUT_SHARD1="${OUT_PREFIX}-00001-of-00002.gguf"
OUT_SHARD2="${OUT_PREFIX}-00002-of-00002.gguf"
cp -f "${BASE_SHARD2}" "${OUT_SHARD2}"

echo "[Done] Zero-overhead Merged & Quantized Shards Ready:"
ls -lh "${OUT_SHARD1}" "${OUT_SHARD2}"
