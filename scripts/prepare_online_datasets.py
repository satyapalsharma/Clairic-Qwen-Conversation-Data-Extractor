#!/usr/bin/env python3
"""Streams & Normalizes Public Multilingual Hugging Face Support Datasets into 6 Clairic Slots.

Uses `datasets.load_dataset(..., streaming=True)` so large corpora (like `AIxBlock/92k-...`)
stream only the requested `max_samples` in seconds on Google Colab without filling disk!

Modes:
1. `--labeler heuristic` (default, $0 API cost, instant): maps dataset category/intent metadata
   + multilingual turn-level hold/escalation/filler rules into validated Clairic slot targets.
2. `--labeler teacher_llm`: uses an OpenAI-compatible System-2 Teacher endpoint (e.g., Gemini,
   OpenRouter, or `Qwen4-35B-A3B` running in `reasoning_effort="high"` mode on Colab G4) to distill
   high-precision turn-anchored annotations into System-1 slot JSONL.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from clairic_qwen4 import (  # noqa: E402
    AnnotatedTranscriptRecord,
    HeuristicSilverLabeler,
    SlotDatasetBuilder,
    Taxonomy,
    TeacherLLMDistiller,
    adapt_hf_rows,
    rebalance_call_center_events,
)
from generate_seed_multilingual import SEED_RECORDS  # noqa: E402


OFFLINE_FIXTURE_ROWS: dict[str, list[dict[str, Any]]] = {
    "aixblock_call_center_en": [
        {
            "transcript": (
                "Customer: Our API gateway has been throwing 503 outage errors for an hour.\n"
                "Agent: Please allow me to put you on hold while our telemetry dashboard loads, it has latency.\n"
                "Agent: Thank you for holding. I am escalating and transferring you to L2 engineering now."
            ),
            "domain": "technical_support",
        }
    ],
    "strova_multi_turn": [
        {"conversation_id": "st_101", "turn_id": 1, "role": "customer", "message": "My order arrived broken and damaged.", "category": "Order", "sub_category": "Damaged item"},
        {"conversation_id": "st_101", "turn_id": 2, "role": "agent", "message": "I am so sorry! I have scheduled a replacement pickup for tomorrow morning.", "category": "Order", "sub_category": "Damaged item"},
    ],
    "bitext_spanish_es": [
        {
            "instruction": "Hola, revisé mi factura y me cobraron dos veces la suscripción mensual.",
            "response": "Disculpe el error. Ya procesé el reembolso del cobro duplicado en su tarjeta.",
            "category": "PAYMENT",
            "intent": "double_charge_refund",
        }
    ],
    "colloquial_hinglish": [
        {
            "messages": [
                {"role": "user", "content": "Bhai login OTP subah se nahi aa raha hai."},
                {"role": "assistant", "content": "Ek second bhai... haan SMS route enable kar diya, ab login ho gaya hoga."},
            ]
        }
    ],
}


def stream_hf_dataset_items(
    ds_key: str,
    ds_cfg: dict[str, Any],
    max_override: int | None,
    offline_fixture: bool = False,
) -> list[dict[str, Any]]:
    limit = max_override if max_override is not None else int(ds_cfg.get("max_samples", 1500))
    adapter = str(ds_cfg["adapter"])
    default_lang = str(ds_cfg.get("default_language", "en"))

    if offline_fixture:
        raw_iter = OFFLINE_FIXTURE_ROWS.get(ds_key, [])
        return adapt_hf_rows(
            raw_iter,
            adapter=adapter,
            source_prefix=ds_key,
            default_language=default_lang,
            max_samples=limit,
        )

    from datasets import load_dataset

    hf_repo = str(ds_cfg["hf_repo"])
    split = str(ds_cfg.get("split", "train"))
    use_parquet_direct = bool(ds_cfg.get("load_parquet_direct", False))
    print(f"[HF Stream] Streaming up to {limit} items from {hf_repo} (split={split}, adapter={adapter})...", flush=True)

    # Stream max(limit * 8, limit) raw rows in case grouped_turns groups ~6-8 turns per conversation
    row_cap = limit * 10 if adapter == "grouped_turns" else limit * 2
    if use_parquet_direct:
        from huggingface_hub import HfApi
        api = HfApi()
        repo_files = [
            f"hf://datasets/{hf_repo}/{f}"
            for f in api.list_repo_files(hf_repo, repo_type="dataset")
            if f.endswith(".parquet") or f.endswith(".csv") or f.endswith(".jsonl")
        ]
        if any(f.endswith(".parquet") for f in repo_files):
            pfiles = [f for f in repo_files if f.endswith(".parquet")]
            ds_stream = load_dataset("parquet", data_files=pfiles, split="train", streaming=True)
        elif any(f.endswith(".csv") for f in repo_files):
            cfiles = [f for f in repo_files if f.endswith(".csv")]
            ds_stream = load_dataset("csv", data_files=cfiles, split="train", streaming=True)
        else:
            ds_stream = load_dataset(hf_repo, split=split, streaming=True)
    else:
        ds_stream = load_dataset(hf_repo, split=split, streaming=True)

    sliced_rows = []
    for idx, r in enumerate(ds_stream):
        if idx >= row_cap:
            break
        sliced_rows.append(dict(r))

    return adapt_hf_rows(
        sliced_rows,
        adapter=adapter,
        source_prefix=ds_key,
        default_language=default_lang,
        max_samples=limit,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & Silver-Label Public Multilingual HF Datasets")
    parser.add_argument("--config", default=str(ROOT / "configs/online_datasets.yaml"))
    parser.add_argument("--taxonomy", default=str(ROOT / "configs/taxonomy.yaml"))
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Optional subset of dataset keys from configs/online_datasets.yaml (default: all).",
    )
    parser.add_argument("--max-per-dataset", type=int, default=None)
    parser.add_argument("--labeler", choices=["heuristic", "teacher_llm"], default="heuristic")
    parser.add_argument("--teacher-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--teacher-api-key", default="EMPTY")
    parser.add_argument("--teacher-model", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--val-ratio", type=float, default=0.12)
    parser.add_argument("--no-rebalance-events", action="store_true")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--offline-fixture-test", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    taxonomy = Taxonomy.from_yaml(args.taxonomy)
    ds_builder = SlotDatasetBuilder(taxonomy)
    heuristic = HeuristicSilverLabeler(taxonomy)
    teacher = (
        TeacherLLMDistiller(
            taxonomy=taxonomy,
            api_base_url=args.teacher_url,
            api_key=args.teacher_api_key,
            model=args.teacher_model,
        )
        if args.labeler == "teacher_llm"
        else None
    )

    selected_keys = args.datasets or list(cfg["datasets"].keys())
    annotated_records: list[AnnotatedTranscriptRecord] = [
        AnnotatedTranscriptRecord.from_dict(x) for x in SEED_RECORDS
    ]

    for key in selected_keys:
        if key not in cfg["datasets"]:
            print(f"[Warn] Skipping unknown dataset key '{key}'")
            continue
        ds_cfg = cfg["datasets"][key]
        try:
            adapted = stream_hf_dataset_items(
                ds_key=key,
                ds_cfg=ds_cfg,
                max_override=args.max_per_dataset,
                offline_fixture=args.offline_fixture_test,
            )
        except Exception as exc:
            print(f"[Warn] Could not stream '{ds_cfg.get('hf_repo')}': {exc} — skipping.")
            continue

        kept = 0
        for item in adapted:
            rec: AnnotatedTranscriptRecord | None = None
            if teacher is not None:
                try:
                    rec = teacher.annotate_item(item)
                except Exception:
                    rec = heuristic.label_adapted_item(item)
            else:
                rec = heuristic.label_adapted_item(item)

            if rec is None:
                continue
            # Validate strictly against taxonomy + turn bounds before accepting!
            try:
                ds_builder.format_slot_targets(rec)
                annotated_records.append(rec)
                kept += 1
            except ValueError:
                continue

        print(f"  -> [{key}] Adapted={len(adapted)}, Validated Clairic transcripts={kept}")

    if not args.no_rebalance_events:
        rebalanced = rebalance_call_center_events(annotated_records, seed=args.seed)
        validated_rebalanced: list[AnnotatedTranscriptRecord] = []
        for rec in rebalanced:
            try:
                ds_builder.format_slot_targets(rec)
                validated_rebalanced.append(rec)
            except ValueError:
                continue
        annotated_records = validated_rebalanced

    rng = random.Random(args.seed)
    rng.shuffle(annotated_records)

    n_val = max(2, int(len(annotated_records) * args.val_ratio))
    val_records = annotated_records[:n_val]
    train_records = annotated_records[n_val:]

    proc_dir = ROOT / "data/processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    train_stats = ds_builder.export_sft_jsonl(train_records, proc_dir / "train_slots.jsonl")
    val_stats = ds_builder.export_sft_jsonl(val_records, proc_dir / "val_slots.jsonl")
    (proc_dir / "val_records.json").write_text(
        json.dumps([r.__dict__ for r in val_records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n[Online Dataset Build Complete]")
    print(f"  Train Stats : {train_stats}")
    print(f"  Val Stats   : {val_stats}")


if __name__ == "__main__":
    main()
