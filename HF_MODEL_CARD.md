---
license: apache-2.0
base_model:
  - Qwen/Qwen4-35B-A3B
  - unsloth/Qwen4-35B-A3B-GGUF
  - wolledotai/Qwen4-35B-A3B-TableFree
  - wolledotai/Qwen4-35B-A3B-TableFree-GGUF
language:
  - en
  - hi
  - es
library_name: gguf
pipeline_tag: text-generation
tags:
  - gguf
  - llama.cpp
  - qwen4
  - mixture-of-experts
  - gated-deltanet
  - clairic
  - system-one
  - structured-extraction
  - contact-center
  - call-center
  - customer-support
  - intent-classification
  - hinglish
  - hindi
  - spanish
datasets:
  - NebulaByte/E-Commerce_Customer_Support_Conversations
  - strova-ai/customer_support_conversations_dataset
  - Faramir/Bitext-customer-support-llm-chatbot-training-dataset-spanish
  - datadhara/call-centre-transcripts-sample
  - ankitdhiman/colloquial-hinglish-conversations
  - FreedomIntelligence/alpaca-gpt4-hindi
---

# Clairic-Qwen-Conversation-Data-Extractor (`Qwen4-35B-A3B`)

**Clairic-Qwen-Conversation-Data-Extractor** brings Cloudflare **Clairic**'s *"System One"* structured extraction philosophy—**zero conversational prose, zero chain-of-thought tax, parallel slot autoregressive decoding, grammar-constrained typed outputs, and statistically calibrated `p_null` + `confidence` telemetry**—to Alibaba's **`Qwen4-35B-A3B`** Mixture-of-Experts backbone for **multilingual contact-center chat and call transcripts**.

It extracts **primary intent, hierarchical sub-intent, turn-anchored hold reasons (`@Txx`), turn-anchored escalation reasons (`@Txx`), resolution status, concise English resolution summaries, detected language, and customer sentiment trajectory** across **English (`en`), Hindi Devanagari (`hi`), Hinglish (`hi_latn`), Spanish (`es`), and bilingual code-switched (`mixed`)** conversations.

---

## Key Architectural Innovations

1. **System-One Zero-Prose Execution (`reasoning_effort=off`):**
   Prompts pre-close Qwen4's reasoning block (`<|im_start|>assistant\n<think>\n\n</think>\n`), suppressing Chain-of-Thought tokens at the tokenizer boundary so 100% of decode compute goes directly into typed slot values.
2. **20B Engram N-Gram Table Offloaded to Host RAM (`0 GB` GPU VRAM):**
   `Qwen4-35B-A3B` bundles a `35B` sparse MoE backbone (`256` routed experts, only `8` routed + `1` shared = **`~3B` active parameters per token**) alongside a **`20B` Per-Layer N-gram lookup table (`per_layer_token_embd.weight`)** stored in Shard `00002-of-00002.gguf`. Passing `-ot "per_layer_token_embd=CPU" --load-mode mmap --lazy-mode on` to `llama-server` keeps the entire `20B` N-gram table in Host RAM / NVMe `mmap`, allowing the `35B` MoE backbone to run at 100% GPU speed on **16 GB (`T4`)** and **24 GB (`L4` / `RTX 4090`)** GPUs!
3. **Gated-DeltaNet-Safe Two-Phase Parallel Slot Decoding:**
   Because `30` of `Qwen4-35B-A3B`'s `40` layers use linear recurrent **`Gated DeltaNet`** states (interleaved `3:1` with **`Qwen Sparse Attention`**), arbitrary 2D tree-attention masks inside a single flat sequence would corrupt recurrent state. Instead, our engine warms the shared transcript prefix once via the 1-token `resolution_status` slot (`--cache-reuse 64`) and fans out the remaining 5 slots concurrently across `--parallel 6` server slots.
4. **Disjoint Step-0 Binary Null-Gate (`"NULL"` vs `"VAL "`):**
   Nullable slots (`escalation_reasons`, `hold_reasons`, `resolution_summary`) are GBNF-constrained at token index `0` to start strictly with **`NULL`** (`token_id=4427`) or **`VAL`** (`token_id=5419`), avoiding shared `<` bracket prefix-token collisions. Step-0 log-odds $\Delta = \log P(\text{NULL}) - \log P(\text{VAL})$ are calibrated via post-training **Temperature Scaling** to yield exact `p_null` probabilities—rejecting casual conversational fillers (*"ek second bhai"*, *"dame un segundito"*, *"give me a sec"*) and de-escalated supervisor threats while preserving suppressed candidates in `guess`.
5. **ASR-Resilient `[Txx]` Turn Grounding:**
   Rather than fragile character offsets that break on noisy ASR transcripts, utterances are indexed `[T01]..[TNN]` and event slots emit `@T02`, `@T06` anchors that automatically hydrate exact speaker labels and verbatim evidence quotes.

---

## Available Quantizations & Hardware Sizing (Two Lineups: Offloaded-Engram & Single-File `TableFree`)

We provide **two independently full-epoch trained & calibrated GGUF lineups** in this repository—both with our trained LoRA baked directly into the weights (**`0 ms` runtime `--lora` overhead!**):

### Lineup A — Single-File `TableFree` Edition *(Zero Sidecar File · `<1–2 GiB` Host RAM · `6s` Boot)*
Trained directly on [`wolledotai/Qwen4-35B-A3B-TableFree`](https://huggingface.co/wolledotai/Qwen4-35B-A3B-TableFree) (`ple_layer_ids = []`, where Qwen4's `41 GB` Layer-2 N-gram table was surgically distilled into the `35B` MoE backbone via Intact-Teacher QAD). **Best for single-file simplicity, low-RAM containers (`4–8 GB` Host RAM), `16 GB` `T4` / consumer GPUs, and zero CPU-to-GPU PCIe lookup latency.**

| Folder / Single-File Variant | Bits | Single `.gguf` File Size | Engram Shard 2 | Target GPU Tier |
| :--- | :---: | :---: | :---: | :--- |
| **`TableFree-Q3_K_S/`** *(3-Bit Single File)* | `3-bit` | **`14.76 GiB`** | **None (`0 GB`)** | **`NVIDIA T4 (16GB)`**, **`L4 (24GB)`**, **`RTX 4080/4090`**, **`24GB+ Mac`** |
| **`TableFree-Q4_K_M/`** *(4-Bit Single File)* | `4-bit` | **`20.41 GiB`** | **None (`0 GB`)** | **`NVIDIA L4 (24GB)`**, **`RTX 3090/4090 (24GB)`**, **`A10G`** |
| **`TableFree-Q8_0/`** *(8-Bit Single File)* | `8-bit` | **`35.59 GiB`** | **None (`0 GB`)** | **`A100 (40GB/80GB)`**, **`L40S (48GB)`**, **`G4 (96GB)`**, **`H100`** |
| **`TableFree-LoRA/`** *(Standalone Adapter)* | `F16` | `2.36 GiB` *(adapter)* | — | Attach via `--lora` to any `wolledotai/Qwen4-35B-A3B-TableFree-GGUF` quant |

### Lineup B — Stock Offloaded-Engram Edition *(Full `20B` N-Gram Table in Host RAM)*
Trained on stock `Qwen4-35B-A3B` (`unsloth/Qwen4-35B-A3B-GGUF`). Shard `00001-of-00002.gguf` runs in GPU VRAM while Shard `00002-of-00002.gguf` (`20B` Engram table) stays in Host RAM via `-ot "per_layer_token_embd=CPU"`. **Best when your server has `16–32+ GB` Host RAM and you want 100% untouched stock lexical N-gram recall.**

| Folder / 2-Shard Variant | Bits | MoE Shard 1 (GPU VRAM) | Engram Shard 2 (Host RAM / `mmap`) | Target GPU Tier |
| :--- | :---: | :---: | :---: | :--- |
| **`Q3_K_S/`** *(3-Bit Merged)* | `3-bit` | **`14.76 GiB`** | `10.73 GiB` (`IQ4_NL`) | **`NVIDIA T4 (16GB)`** / **`L4 (24GB)`** (`~15.8 GiB` VRAM used) |
| **`Q4_K_M/`** *(4-Bit Merged)* | `4-bit` | **`20.43 GiB`** | `10.73 GiB` (`IQ4_NL`) | **`NVIDIA L4 (24GB)`**, **`RTX 3090/4090 (24GB)`**, **`A10G`** |
| **`Q8_0/`** *(8-Bit Near-Lossless Merged)* | `8-bit` | **`35.61 GiB`** | `20.27 GiB` (`Q8_0`) | **`A100 (40GB/80GB)`**, **`L40S (48GB)`**, **`RTX PRO 6000 G4 (96GB)`**, **`H100`** |
| **`LoRA/`** *(Standalone Adapter)* | `F16` | `2.36 GiB` *(adapter)* | — | Attach via `--lora` to any `unsloth/Qwen4-35B-A3B-GGUF` base quant |

> **Important Note:** For **Lineup A (`TableFree-*`)**, download the single `.gguf` file and use `configs/calibration_tablefree.json` (no `-ot per_layer_token_embd=CPU` needed). For **Lineup B (`Q3_K_S/`, `Q4_K_M/`, `Q8_0/`)**, download **both** `-00001-of-00002.gguf` and `-00002-of-00002.gguf` into the same folder, pass `-00001-of-00002.gguf` to `llama-server --model` with `-ot "per_layer_token_embd=CPU"`, and use `configs/calibration.json`.

---

## 6 Parallel Extraction Slots

| Slot Name | Nullable? | Format & Constraint | Description |
| :--- | :---: | :--- | :--- |
| **`intent_hierarchy`** | No | `intent::sub_intent` *(coupled GBNF tree)* | Primary intent coupled with valid child sub-intent (28 fine-grained pairs; prevents cross-branch taxonomy mismatch). |
| **`escalation_reasons`** | **Yes** | `NULL` \| `VAL reason@Txx \| ...` | Multi-label escalation drivers grounded to turn IDs (distinguishes actual transfers/escalations from de-escalated threats). |
| **`hold_reasons`** | **Yes** | `NULL` \| `VAL reason@Txx \| ...` | Multi-event hold categories grounded to turn IDs (distinguishes real holds from casual same-turn fillers). |
| **`resolution_status`** | No | Single enum (`resolved`, `escalated_pending`, ...) | Final call/chat outcome status; warms the shared transcript prefix cache in Phase 1. |
| **`resolution_summary`** | **Yes** | `NULL` \| `VAL <concise English summary>` | Cross-lingual factual English action/outcome summary ($\le 25$ words, even when source transcript is Hindi/Hinglish/Spanish). |
| **`language_and_sentiment`** | No | `lang::sentiment_trajectory` | Transcript language (`en`, `hi`, `hi_latn`, `es`, `mixed`) + customer sentiment arc (`frustrated_to_satisfied`, `remained_frustrated`, etc.). |

---

## Training, Calibration & Live `L4` Latency Benchmarks

### 1. Full-Epoch Training & Held-Out Multilingual Accuracy (`EN` / `ES` / `Hinglish` / `Hindi`)
Trained via **Unsloth `2026.12.8` (`gguf_packed=True`)** with response-only loss masking (`r=16`, `lora_alpha=32`, `931M` trainable LoRA parameters across all `256` routed MoE experts and `Gated-DeltaNet`/`QSA` projections), converging from **`1.7390` $\rightarrow$ `0.0380` loss** (`0.1622` epoch average):

| Clairic Slot | Stock + Engram Held-Out Acc | Stock ECE | `TableFree` Single-File Acc | `TableFree` ECE |
| :--- | :---: | :---: | :---: | :---: |
| **`escalation_reasons` (`@Txx` + Null Gate)** | **`100.0%`** *(Exact Match)* | **`0.0000`** | **`100.0%`** *(Exact Match)* | **`0.0000`** |
| **`hold_reasons` (`@Txx` + Filler Hard-Negatives)** | **`100.0%`** *(Exact Match)* | **`0.0000`** | **`100.0%`** *(Exact Match)* | **`0.0011`** |
| **`resolution_summary` (Null Gate)** | **`100.0%`** | **`0.0000`** | **`100.0%`** | **`0.0000`** |
| **`language_and_sentiment`** | **`87.5%`** *(Exact Match)* | `0.1210` | **`93.8%`** *(Exact Match)* | **`0.0416`** |
| **`resolution_status`** | **`75.0%`** *(Exact Match)* | `0.0984` | **`81.3%`** *(Exact Match)* | **`0.0907`** |
| **`intent_hierarchy` (28 Fine-Grained Pairs)** | **`75.0%`** *(Exact Match)* | `0.0959` | **`68.8%`** *(Exact Match)* | `0.1544` |

### 2. Live C++ `llama-server` Latency & Memory Benchmarks (`NVIDIA L4 24GB` & `NVIDIA T4 16GB`)

| Execution Engine & Hardware | Boot Time | GPU VRAM Used | Mean Fresh (All 6 Slots) | Mean Cached (All 6 Slots) | Short Chat (`3` Turns) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch / Unsloth Eval Wrapper (`L4 24GB`) | — | `~21.6 GiB` | `~63,600 ms` | — | `51,820 ms` |
| C++ `llama-server` (`L4 24GB`, Runtime `--lora`) | `63.1 s` | `19.0 GiB` | `5,734.8 ms` | `3,536.7 ms` | `3,873.6 ms` |
| **C++ `llama-server` (`L4 24GB`, Merged `Q3_K_S` + CPU Engram)** | `53.1 s` | **`15.8 GiB`** | **`2,990.9 ms` (`2.99s`)** | **`1,721.3 ms` (`1.72s`)** | **`1,508.3 ms` (`1.51s`)** |
| **C++ `llama-server` (`T4 16GB`, Merged `TableFree-Q3_K_S` Single-File)** | **`6.02 s`** | **`14.2 GiB`** | **`4,801.9 ms` (`4.80s`)** | **`2,671.6 ms` (`2.67s`)** | **`2,321.8 ms` (`2.32s`)** |

---

## Quickstart: Serving with `llama-server` (`unslothai/llama.cpp`)

> Requires [`unslothai/llama.cpp`](https://github.com/unslothai/llama.cpp/releases) (`b13171-mix-fb9792b` or newer) for `Qwen4` (`qwen4exp`) + `per_layer_token_embd` support.

```bash
# Option A (Single-File TableFree — NO second shard, <1-2 GiB Host RAM, 6s boot!):
./llama-server \
  --model ./TableFree-Q3_K_S/Clairic-Qwen4-35B-A3B-TableFree-Q3_K_S.gguf \
  -ngl 99 \
  --flash-attn on \
  --parallel 6 \
  --cont-batching \
  --cache-reuse 64 \
  --ctx-size 32768 \
  --port 8000
# (Tip: on a tight 14.5 GiB Tesla T4 with --ctx-size 32768, add -ctk q8_0 -ctv q8_0 -ot "blk\.(3[6-9])\.ffn_.*_exps=CPU")

# Option B (Stock Offloaded-Engram — 20B N-gram table offloaded to Host RAM):
./llama-server \
  --model ./Q3_K_S/Clairic-Qwen4-35B-A3B-Q3_K_S-00001-of-00002.gguf \
  --load-mode mmap \
  --lazy-mode on \
  -ot "per_layer_token_embd=CPU" \
  -ngl 99 \
  --flash-attn on \
  --parallel 6 \
  --cont-batching \
  --cache-reuse 64 \
  --ctx-size 32768 \
  --port 8000
```

### Python Parallel-Slot Client ([`satyapalsharma/Clairic-Qwen-Conversation-Data-Extractor`](https://github.com/satyapalsharma/Clairic-Qwen-Conversation-Data-Extractor))
Clone the companion GitHub codebase (`git clone https://github.com/satyapalsharma/Clairic-Qwen-Conversation-Data-Extractor.git`) for automatic `[T01]..[TNN]` multilingual turn normalization, GBNF schema compilation from `taxonomy.yaml`, calibrated `p_null` gating, and human-QA confidence routing:

```python
from clairic_qwen4 import CalibrationStore, ClairicQwen4Engine, LlamaServerBackend, Taxonomy

taxonomy = Taxonomy.from_yaml("configs/taxonomy.yaml")
calibration = CalibrationStore.load("configs/calibration.json")
engine = ClairicQwen4Engine(
    taxonomy=taxonomy,
    backend=LlamaServerBackend(base_url="http://127.0.0.1:8000"),
    calibration=calibration,
    warm_prefix_first=True,
)

transcript = """
[00:04] Customer: Bhai mera 2499 ka order cancel kiye 10 din ho gaye par refund bank me nahi aaya.
[00:11] Agent: Kya main aapka order ID check karne ke liye call 1 minute hold par rakh sakta hoon?
[01:28] Agent: Hold par rehne ke liye shukriya. Refund gateway par stuck hai aur amount mere L1 limit se upar hai.
[01:36] Customer: Yaar abhi apne supervisor se meri baat karao!
[02:35] Agent: Sir maine L2 billing supervisor ko case escalate kar diya hai instant NEFT payout ke liye.
"""

result = engine.extract(transcript, transcript_id="call_hinglish_01")
print(result.to_json(indent=2))
```

### Sample Typed Output
```json
{
  "transcript_id": "call_hinglish_01",
  "detected_language": { "value": "hi_latn", "p_null": 0.0, "confidence": 0.9778 },
  "intent_hierarchy": {
    "value": { "intent": "billing_and_payments", "sub_intent": "refund_delayed" },
    "p_null": 0.0,
    "confidence": 0.8786
  },
  "escalation_reasons": {
    "value": [
      {
        "reason": "agent_policy_or_authority_limit",
        "turn_id": "T03",
        "speaker": "AGENT",
        "evidence_quote": "Hold par rehne ke liye shukriya. Refund gateway par stuck hai aur amount mere L1 limit se upar hai."
      }
    ],
    "p_null": 0.0,
    "confidence": 1.0
  },
  "hold_reasons": {
    "value": [
      {
        "reason": "crm_or_account_lookup",
        "turn_id": "T02",
        "speaker": "AGENT",
        "evidence_quote": "Kya main aapka order ID check karne ke liye call 1 minute hold par rakh sakta hoon?"
      }
    ],
    "p_null": 0.0,
    "confidence": 1.0
  },
  "resolution_status": { "value": "escalated_pending", "p_null": 0.0, "confidence": 0.944 },
  "resolution_summary": {
    "value": "Escalated billing_and_payments (refund_delayed) due to agent_policy_or_authority_limit",
    "p_null": 0.0,
    "confidence": 1.0
  },
  "sentiment_trajectory": { "value": "remained_frustrated", "p_null": 0.0, "confidence": 0.9778 },
  "route_to_human_qa": false
}
```

---

## Limitations & Responsible Use
* **Domain Taxonomy Alignment:** Out of the box, the model is trained against the 28-sub-intent contact-center taxonomy in `configs/taxonomy.yaml`. If adding brand-new domain categories without re-training, update `configs/taxonomy.yaml` (which updates GBNF constraints immediately) and monitor `route_to_human_qa` flags for low-confidence slots.
* **Calibration Drift:** Temperature parameters in `configs/calibration.json` were fitted on held-out multilingual support dialogues; re-run `scripts/fit_calibration.py` on ~200–500 in-domain transcripts for optimal `p_null` thresholding in specialized verticals (e.g., healthcare or regulated banking).

## License
Released under the **Apache-2.0** license, inheriting from `Qwen/Qwen4-35B-A3B`.
