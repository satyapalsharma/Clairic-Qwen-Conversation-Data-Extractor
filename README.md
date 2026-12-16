# Clairic-Qwen-Conversation-Data-Extractor (`Qwen4-35B-A3B`)

[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-coldblood1%2FClairic--Qwen--Conversation--Data--Extractor-ffc107)](https://huggingface.co/coldblood1/Clairic-Qwen-Conversation-Data-Extractor)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen4--35B--A3B%20(3B%20Active)-6f42c1)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![Languages](https://img.shields.io/badge/Languages-English%20%7C%20Hindi%20%7C%20Hinglish%20%7C%20Spanish-0d6efd)](#supported-languages--6-parallel-slots)
[![License](https://img.shields.io/badge/License-Apache--2.0-198754)](https://opensource.org/licenses/Apache-2.0)

**System-One Multilingual Contact-Center Conversation Data Extractor** inspired by Cloudflare **Clairic** and built on **`Qwen/Qwen4-35B-A3B`** (`35B` MoE with `~3B` active parameters/token + `3:1` `Gated-DeltaNet` / `Qwen Sparse Attention` + `20B` Engram N-gram lookup table offloaded to Host RAM).

Designed to extract **coupled `intent::sub_intent`, turn-anchored `hold_reasons@Txx`, turn-anchored `escalation_reasons@Txx`, `resolution_status`, cross-lingual English `resolution_summary`, language, and customer sentiment trajectory**—with **calibrated `p_null`**, **calibrated `confidence`**, **`guess` preservation**, and **automated human-QA routing**—in **`1.5s – 3.0s`** on a single **`NVIDIA L4 (24GB)`** or **`NVIDIA T4 (16GB)`** GPU.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Raw Call / Chat Transcript<br/>(EN / HI / Hinglish / ES)"] --> B["Multilingual Turn Normalizer<br/>[T01]..[TNN] + Speaker Canonicalization"]
    B --> C["Phase 1: Single Transcript Prefill<br/>(Slot: resolution_status, --cache-reuse 64)<br/>20B Engram in Host RAM (-ot CPU)"]
    C --> D1["Slot 1: intent::sub_intent<br/>(Coupled GBNF Tree)"]
    C --> D2["Slot 2: escalation_reasons@Txx<br/>(NULL | VAL + Step-0 Logprobs)"]
    C --> D3["Slot 3: hold_reasons@Txx<br/>(NULL | VAL + Filler Rejection)"]
    C --> D4["Slot 5: resolution_summary<br/>(Cross-Lingual Factual English)"]
    C --> D5["Slot 6: language::sentiment"]
    D1 & D2 & D3 & D4 & D5 --> E["Temperature Calibrator<br/>(p_null Gate + Confidence + @Txx Quote Hydration)"]
    E --> F["Typed JSON Payload +<br/>Human QA Router (conf < 0.72)"]
```

### Why This Design Works on `Qwen4-35B-A3B` + `16GB–24GB` GPUs
1. **Zero Prose & Zero CoT Tax (`reasoning_effort=off`):** Pre-closes `<think>\n\n</think>\n` at the prompt boundary and skips JSON syntax generation—no wasted tokens on braces, keys, or conversational chatter.
2. **20B Engram Offloaded to Host RAM (`0 GB` VRAM):** `-ot "per_layer_token_embd=CPU" --load-mode mmap --lazy-mode on` keeps Shard 2 (`20B` N-gram table) in Host RAM/SSD `mmap`, leaving 100% of GPU VRAM for the active `35B` MoE layers.
3. **Disjoint Step-0 Binary Null Gate (`NULL` vs `VAL`):** Avoids the `<NULL>`/`<VAL>` shared-`<`-token collision. Token `0` log-odds between `NULL` (`id=4427`) and `VAL` (`id=5419`) are calibrated via post-training Temperature Scaling to reject casual conversational fillers (*"ek second bhai"*, *"dame un segundito"*) with `p_null >= 0.99`.
4. **Zero-Overhead Merged GGUFs (`1.92x` Faster than `--lora`):** Baking the trained LoRA directly into Shard 1 eliminates 256-expert runtime LoRA matmul branches in `llama-server`, cutting latency by **`47.85%`** and saving **`3.27 GB` VRAM**.

---

## Pre-Quantized Weights on Hugging Face (Two Complete Lineups!)

Download either **Single-File `TableFree` GGUFs** (*zero `20B` Engram sidecar shard, `6s` boot, `<1–2 GiB` Host RAM*) or **Stock Offloaded-Engram GGUFs** (*full `20B` N-gram table offloaded to Host RAM*) from **[`coldblood1/Clairic-Qwen-Conversation-Data-Extractor`](https://huggingface.co/coldblood1/Clairic-Qwen-Conversation-Data-Extractor)**:

### Lineup A — Single-File `TableFree` Edition *(No Shard 2 · `<1–2 GiB` Host RAM · `6s` Boot)*
| Hugging Face Variant | Bits | Single `.gguf` File | Engram Shard 2 | Recommended Hardware |
| :--- | :---: | :---: | :---: | :--- |
| **`TableFree-Q3_K_S/`** | `3-bit` | `14.76 GiB` | **None (`0 GB`)** | **`NVIDIA T4 (16GB)`**, **`NVIDIA L4 (24GB)`**, **`RTX 4080/4090`**, **`24GB+ Mac`** |
| **`TableFree-Q4_K_M/`** | `4-bit` | `20.41 GiB` | **None (`0 GB`)** | **`NVIDIA L4 (24GB)`**, **`RTX 3090 / 4090 (24GB)`**, **`A10G`** |
| **`TableFree-Q8_0/`** | `8-bit` | `35.59 GiB` | **None (`0 GB`)** | **`A100 (40/80GB)`**, **`L40S (48GB)`**, **`RTX PRO 6000 G4 (96GB)`**, **`H100`** |
| **`TableFree-LoRA/`** | `F16` | `2.36 GiB` *(adapter)* | — | Hot-attach via `--lora` to any `wolledotai/Qwen4-35B-A3B-TableFree-GGUF` quant |

### Lineup B — Stock Offloaded-Engram Edition *(Full `20B` N-Gram Table in Host RAM)*
| Hugging Face Variant | Bits | MoE Shard 1 (VRAM) | Engram Shard 2 (Host RAM) | Recommended Hardware |
| :--- | :---: | :---: | :---: | :--- |
| **`Q3_K_S/`** | `3-bit` | `14.76 GiB` | `10.73 GiB` (`IQ4_NL`) | **`NVIDIA T4 (16GB)`** & **`NVIDIA L4 (24GB)`** (`15.8 GiB` VRAM used) |
| **`Q4_K_M/`** | `4-bit` | `20.43 GiB` | `10.73 GiB` (`IQ4_NL`) | **`NVIDIA L4 (24GB)`**, **`RTX 3090 / 4090 (24GB)`**, **`A10G`** |
| **`Q8_0/`** | `8-bit` | `35.61 GiB` | `20.27 GiB` (`Q8_0`) | **`A100 (40/80GB)`**, **`L40S (48GB)`**, **`RTX PRO 6000 G4 (96GB)`**, **`H100`** |
| **`LoRA/`** | `F16` | `2.36 GiB` *(adapter)* | — | Hot-attach via `--lora` to any `Qwen4-35B-A3B` base GGUF |

---

## Benchmarks

### 1. Held-Out Multilingual Accuracy (`EN`, `ES`, `Hinglish`, `Hindi Devanagari`)
| Clairic Slot | Stock + Engram Acc | `TableFree` Single-File Acc | Highlights |
| :--- | :---: | :---: | :--- |
| **`escalation_reasons`** | **`100.0%`** *(ECE `0.0000`)* | **`100.0%`** *(ECE `0.0000`)* | Pinpoints exact reason + `@Txx` turn ID; ignores de-escalated threats |
| **`hold_reasons`** | **`100.0%`** *(ECE `0.0000`)* | **`100.0%`** *(ECE `0.0011`)* | Pinpoints exact hold reason + `@Txx`; rejects *"ek second"* / *"un segundito"* fillers |
| **`resolution_summary`** | **`100.0%`** *(Null Gate)* | **`100.0%`** *(Null Gate)* | Generates concise English action summary even from Devanagari Hindi & Spanish |
| **`language_and_sentiment`** | **`87.5%`** *(Exact Match)* | **`93.8%`** *(Exact Match)* | Joint language (`en`/`hi`/`hi_latn`/`es`/`mixed`) + sentiment trajectory |
| **`resolution_status`** | **`75.0%`** *(Exact Match)* | **`81.3%`** *(Exact Match)* | Single-token enum (`resolved`, `escalated_pending`, `partially_resolved`, ...) |
| **`intent_hierarchy`** | **`75.0%`** *(Exact Match)* | **`68.8%`** *(Exact Match)* | Coupled 28-pair `intent::sub_intent` tree; low-confidence predictions auto-route to QA |

### 2. Live C++ `llama-server` Latency Benchmarks (`NVIDIA L4 24GB` & `NVIDIA T4 16GB`, All 6 Slots)
| Serving Mode & Hardware | Boot | GPU VRAM | Mean Fresh Transcript | Mean Cached Prefix | Short Chat (`3` Turns) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch / Unsloth Wrapper (`L4 24GB`) | — | `~21.6 GiB` | `~63,600 ms` | — | `51,820 ms` |
| C++ `llama-server` (`L4 24GB`, Runtime `--lora`) | `63.1s` | `19.0 GiB` | `5,734.8 ms` | `3,536.7 ms` | `3,873.6 ms` |
| **C++ `llama-server` (`L4 24GB`, Merged `Q3_K_S` + CPU Engram)** | `53.1s` | **`15.8 GiB`** | **`2,990.9 ms` (`2.99s`)** | **`1,721.3 ms` (`1.72s`)** | **`1,508.3 ms` (`1.51s`)** |
| **C++ `llama-server` (`T4 16GB`, Merged `TableFree-Q3_K_S` Single-File)** | **`6.02s`** | **`14.2 GiB`** | **`4,801.9 ms` (`4.80s`)** | **`2,671.6 ms` (`2.67s`)** | **`2,321.8 ms` (`2.32s`)** |

---

## Repository Structure

```text
├── configs/
│   ├── taxonomy.yaml              # Editable intent::sub_intent, hold, escalation & QA thresholds
│   ├── calibration.json           # Fitted Temperature Scaling table (Stock + Engram)
│   ├── calibration_tablefree.json # Fitted Temperature Scaling table (TableFree Single-File)
│   ├── online_datasets.yaml       # 7 public multilingual Hugging Face datasets config
│   ├── train_colab_unsloth.yaml   # Colab G4 / A100 / L4 / T4 training profile (Stock + Engram)
│   ├── train_colab_tablefree.yaml # Colab training profile (TableFree single-file QAD backbone)
│   └── serve_profiles.yaml        # Memory-engineered L4 (24GB) & T4 (16GB) serving specs
├── src/clairic_qwen4/
│   ├── schema.py                  # TypedField[T] (value, p_null, confidence, guess) & Taxonomy
│   ├── transcript.py              # Multilingual speaker canonicalizer & [T01]..[TNN] turn indexer
│   ├── grammar.py                 # Automatic GBNF (llama-server) & regex (vLLM xgrammar) compiler
│   ├── slots.py                   # Shared-prefix parallel-slot prompt builder & turn-quote parser
│   ├── calibration.py             # Zero-SciPy 1D NLL Temperature Scaling & ECE evaluator
│   ├── dataset_builder.py         # 6-slot dataset exploder & schema validator
│   ├── online_ingest.py           # HF schema adapters, silver labeler & Teacher LLM distiller
│   └── engine.py                  # Async 2-phase prefix-warmup parallel-slot inference engine
├── scripts/
│   ├── prepare_online_datasets.py # Streams & balances public EN/ES/Hinglish/Hindi HF datasets
│   ├── colab_train_unsloth.py     # Unsloth packed-GGUF LoRA trainer + GGUF LoRA exporter
│   ├── merge_lora_gguf.sh         # Split-shard LoRA merger + imatrix requantizer (0ms overhead)
│   ├── fit_calibration.py         # Post-training p_null & confidence temperature fitter
│   ├── serve_l4_24gb.sh           # Production L4 (24GB) llama-server launcher (Engram offloaded)
│   ├── serve_t4_16gb.sh           # Production T4 (16GB) llama-server launcher (Engram offloaded)
│   ├── serve_tablefree.sh         # Single-file TableFree launcher (zero Engram shard, <1-2 GiB RAM)
│   └── run_demo_extraction.py     # End-to-end multilingual CLI demo (mock, llama-server, vLLM)
├── notebooks/
│   └── colab_qwen4_35b_a3b_clairic_train.ipynb
└── tests/
    ├── test_pipeline.py
    └── test_online_ingest.py
```

---

## Quickstart

### 1. Install & Run Tests Locally (Zero Heavy Dependencies — Pure Stdlib + `PyYAML`)
```bash
pip install -e .
python3 -m unittest discover -s tests -v
python3 scripts/run_demo_extraction.py --backend mock
```

### 2. Download Merged Quant from Hugging Face & Serve (`TableFree` Single-File or Stock Engram)
```bash
pip install -U huggingface_hub

# Option A: Single-File TableFree (14.76 GiB total, no Shard 2, <1-2 GiB Host RAM, 6s boot!)
hf download coldblood1/Clairic-Qwen-Conversation-Data-Extractor \
  --include "TableFree-Q3_K_S/*" --local-dir ./models
MODEL_GGUF=./models/TableFree-Q3_K_S/Clairic-Qwen4-35B-A3B-TableFree-Q3_K_S.gguf \
./scripts/serve_tablefree.sh

# Option B: Stock Offloaded-Engram (20B Engram offloaded to Host RAM)
hf download coldblood1/Clairic-Qwen-Conversation-Data-Extractor \
  --include "Q3_K_S/*" --local-dir ./models
MODEL_GGUF=./models/Q3_K_S/Clairic-Qwen4-35B-A3B-Q3_K_S-00001-of-00002.gguf \
./scripts/serve_l4_24gb.sh

# Run live parallel-slot extraction:
python3 scripts/run_demo_extraction.py --backend llama_server --server-url http://127.0.0.1:8000
```

### 3. Re-Train on Custom Taxonomy (Google Colab `G4 96GB` / `A100` / `L4`)
1. Edit `configs/taxonomy.yaml` with your custom intents, hold reasons, and escalation reasons (GBNF grammars recompile automatically).
2. Build training slots from public Hugging Face datasets (or your own annotated JSON):
   ```bash
   python3 scripts/prepare_online_datasets.py --max-per-dataset 500 --labeler heuristic
   ```
3. Train and export LoRA GGUF, then bake into base GGUF for `0ms` runtime overhead:
   ```bash
   python3 scripts/colab_train_unsloth.py --config configs/train_colab_unsloth.yaml
   TARGET_QUANT=Q4_K_M ./scripts/merge_lora_gguf.sh
   ```

---

## License
Apache-2.0.
