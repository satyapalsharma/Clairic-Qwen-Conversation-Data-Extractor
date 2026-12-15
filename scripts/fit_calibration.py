#!/usr/bin/env python3
"""Post-Training Clairic Calibration Script (`p_null` binary gate & slot confidence).

Can run either:
1. Against a live `llama-server` / `vLLM` endpoint on held-out annotated transcripts (`--server-url`), OR
2. In `--simulate-uncalibrated` mode to verify temperature scaling & ECE reduction offline.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clairic_qwen4 import (  # noqa: E402
    AnnotatedTranscriptRecord,
    CalibrationStore,
    LlamaServerBackend,
    SLOT_NAMES,
    SlotDatasetBuilder,
    SlotGrammarCompiler,
    SlotPromptBuilder,
    Taxonomy,
    normalize_transcript,
)


async def collect_live_stats(
    records: list[AnnotatedTranscriptRecord],
    taxonomy: Taxonomy,
    server_url: str,
) -> tuple[dict[str, list[tuple[float, bool]]], dict[str, list[tuple[float, bool]]]]:
    backend = LlamaServerBackend(base_url=server_url)
    compiler = SlotGrammarCompiler(taxonomy)
    builder = SlotPromptBuilder(taxonomy)
    ds_builder = SlotDatasetBuilder(taxonomy)

    null_obs: dict[str, list[tuple[float, bool]]] = {s: [] for s in SLOT_NAMES}
    conf_obs: dict[str, list[tuple[float, bool]]] = {s: [] for s in SLOT_NAMES}

    for rec in records:
        norm = normalize_transcript(rec.turns, transcript_id=rec.transcript_id)
        shared = builder.build_shared_prefix(norm)
        gold_targets = ds_builder.format_slot_targets(rec)

        for slot in SLOT_NAMES:
            constraint = compiler.get(slot)
            prompt = builder.build_raw_completion_prompt(norm, slot, shared_prefix=shared)
            resp = await backend.generate_slot(slot, prompt, constraint)
            pred = resp.text.strip()
            gold = gold_targets[slot]

            if constraint.nullable:
                lp_null = resp.step0_top_logprobs.get("NULL", -3.0)
                lp_val = resp.step0_top_logprobs.get("VAL", -3.0)
                null_obs[slot].append((lp_null - lp_val, gold == "NULL"))

            if resp.sequence_logprobs:
                mean_lp = sum(resp.sequence_logprobs) / len(resp.sequence_logprobs)
                raw_conf = min(max(math.exp(mean_lp), 1e-5), 1.0 - 1e-5)
                conf_obs[slot].append((raw_conf, pred == gold))

    return null_obs, conf_obs


def simulate_overconfident_observations(
    seed: int = 42,
    n_samples: int = 400,
) -> tuple[dict[str, list[tuple[float, bool]]], dict[str, list[tuple[float, bool]]]]:
    """Generates realistic overconfident uncalibrated LLM logits (typical post-SFT T_true ~ 1.75)."""
    rng = random.Random(seed)
    null_obs: dict[str, list[tuple[float, bool]]] = {}
    conf_obs: dict[str, list[tuple[float, bool]]] = {}

    for slot in ("escalation_reasons", "hold_reasons", "resolution_summary"):
        samples: list[tuple[float, bool]] = []
        for _ in range(n_samples):
            true_logit = rng.gauss(0.35, 1.4)
            true_p_null = 1.0 / (1.0 + math.exp(-true_logit))
            y_null = rng.random() < true_p_null
            # Post-SFT models typically emit sharper/overconfident logits (~1.8x true scale)
            raw_delta = true_logit * 1.85 + 0.25
            samples.append((raw_delta, y_null))
        null_obs[slot] = samples

    for slot in SLOT_NAMES:
        c_samples: list[tuple[float, bool]] = []
        for _ in range(n_samples):
            true_acc_logit = rng.gauss(1.1, 1.0)
            true_acc = 1.0 / (1.0 + math.exp(-true_acc_logit))
            ok = rng.random() < true_acc
            overconf_prob = 1.0 / (1.0 + math.exp(-(true_acc_logit * 1.7)))
            c_samples.append((min(max(overconf_prob, 1e-5), 1.0 - 1e-5), ok))
        conf_obs[slot] = c_samples

    return null_obs, conf_obs


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Clairic per-slot Temperature Scaling parameters")
    parser.add_argument("--taxonomy", default=str(ROOT / "configs/taxonomy.yaml"))
    parser.add_argument("--val-records", default=str(ROOT / "data/processed/val_records.json"))
    parser.add_argument("--server-url", default="", help="Live llama-server URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument("--simulate-uncalibrated", action="store_true")
    parser.add_argument("--output", default=str(ROOT / "configs/calibration.json"))
    args = parser.parse_args()

    taxonomy = Taxonomy.from_yaml(args.taxonomy)
    store = CalibrationStore.default_for_slots(SLOT_NAMES)

    if args.simulate_uncalibrated or not args.server_url:
        print("[Calibration] Running offline calibration fit on simulated post-SFT logit distribution...")
        null_obs, conf_obs = simulate_overconfident_observations()
    else:
        raw_list = json.loads(Path(args.val_records).read_text(encoding="utf-8"))
        records = [AnnotatedTranscriptRecord.from_dict(x) for x in raw_list]
        print(f"[Calibration] Collecting live logprobs for {len(records)} transcripts from {args.server_url}...")
        null_obs, conf_obs = asyncio.run(collect_live_stats(records, taxonomy, args.server_url))

    print("\nSlot                     | Null Temp | Null ECE (Before -> After) | Conf Temp | Conf ECE (Before -> After)")
    print("-" * 106)
    for slot in SLOT_NAMES:
        cal = store.get(slot)
        n_str = "N/A      "
        n_ece = "N/A                       "
        if slot in null_obs and null_obs[slot]:
            deltas = [x[0] for x in null_obs[slot]]
            ys = [x[1] for x in null_obs[slot]]
            res_n = cal.fit_null_gate(deltas, ys)
            n_str = f"{res_n['null_temperature']:<9.4f}"
            n_ece = f"{res_n['ece_before']:.4f} -> {res_n['ece_after']:.4f}          "

        c_str = "1.0000   "
        c_ece = "N/A"
        if slot in conf_obs and conf_obs[slot]:
            confs = [x[0] for x in conf_obs[slot]]
            oks = [x[1] for x in conf_obs[slot]]
            res_c = cal.fit_confidence_temperature(confs, oks)
            c_str = f"{res_c['confidence_temperature']:<9.4f}"
            c_ece = f"{res_c['ece_before']:.4f} -> {res_c['ece_after']:.4f}"

        print(f"{slot:<24} | {n_str} | {n_ece} | {c_str} | {c_ece}")

    store.save(args.output)
    print(f"\n[Saved] Calibration table written to {args.output}")


if __name__ == "__main__":
    main()
