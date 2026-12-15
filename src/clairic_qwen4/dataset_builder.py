"""Explodes annotated multilingual transcripts into parallel-slot SFT JSONL examples.

Validates every label against `Taxonomy` so training targets strictly obey the exact same
grammar that `llama-server` (GBNF) and `vLLM` (xgrammar) enforce at inference time.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .schema import Taxonomy
from .slots import SLOT_NAMES, SlotPromptBuilder
from .transcript import normalize_transcript


@dataclass
class AnnotatedTranscriptRecord:
    """Canonical ground-truth annotation for a single multilingual call/chat transcript."""

    transcript_id: str
    language: str
    turns: list[dict[str, Any]] | str
    intent: str
    sub_intent: str
    escalation_reasons: list[dict[str, str]]  # [{"reason": "...", "turn_id": "T14"}, ...] or []
    hold_reasons: list[dict[str, str]]        # [{"reason": "...", "turn_id": "T06"}, ...] or []
    resolution_status: str
    resolution_summary: str | None
    sentiment_trajectory: str
    notes: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AnnotatedTranscriptRecord":
        return cls(
            transcript_id=str(d["transcript_id"]),
            language=str(d["language"]),
            turns=d["turns"],
            intent=str(d["intent"]),
            sub_intent=str(d["sub_intent"]),
            escalation_reasons=list(d.get("escalation_reasons") or []),
            hold_reasons=list(d.get("hold_reasons") or []),
            resolution_status=str(d["resolution_status"]),
            resolution_summary=d.get("resolution_summary"),
            sentiment_trajectory=str(d["sentiment_trajectory"]),
            notes=str(d.get("notes", "")),
        )


class SlotDatasetBuilder:
    """Converts ground-truth transcript records into Qwen4 `reasoning_effort=none` SFT rows."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self.taxonomy = taxonomy
        self.prompt_builder = SlotPromptBuilder(taxonomy)

    def format_slot_targets(self, rec: AnnotatedTranscriptRecord) -> dict[str, str]:
        tx = self.taxonomy
        if rec.language not in tx.supported_languages:
            raise ValueError(f"[{rec.transcript_id}] Unsupported language: {rec.language}")
        if not tx.is_valid_intent_pair(rec.intent, rec.sub_intent):
            raise ValueError(
                f"[{rec.transcript_id}] Invalid intent::sub_intent '{rec.intent}::{rec.sub_intent}'"
            )
        if rec.resolution_status not in tx.resolution_statuses:
            raise ValueError(
                f"[{rec.transcript_id}] Invalid resolution_status '{rec.resolution_status}'"
            )
        if rec.sentiment_trajectory not in tx.sentiment_trajectories:
            raise ValueError(
                f"[{rec.transcript_id}] Invalid sentiment_trajectory '{rec.sentiment_trajectory}'"
            )

        norm = normalize_transcript(rec.turns, transcript_id=rec.transcript_id)

        # Escalations
        if not rec.escalation_reasons:
            esc_target = "NULL"
        else:
            parts: list[str] = []
            for item in rec.escalation_reasons:
                reason = item["reason"]
                if reason not in tx.escalation_reasons:
                    raise ValueError(f"[{rec.transcript_id}] Invalid escalation reason '{reason}'")
                turn_obj = norm.get_turn(item["turn_id"])
                if turn_obj is None:
                    raise ValueError(
                        f"[{rec.transcript_id}] Escalation turn '{item['turn_id']}' out of range"
                    )
                parts.append(f"{reason}@{turn_obj.turn_id}")
            esc_target = "VAL " + " | ".join(parts)

        # Holds
        if not rec.hold_reasons:
            hold_target = "NULL"
        else:
            parts = []
            for item in rec.hold_reasons:
                reason = item["reason"]
                if reason not in tx.hold_reasons:
                    raise ValueError(f"[{rec.transcript_id}] Invalid hold reason '{reason}'")
                turn_obj = norm.get_turn(item["turn_id"])
                if turn_obj is None:
                    raise ValueError(
                        f"[{rec.transcript_id}] Hold turn '{item['turn_id']}' out of range"
                    )
                parts.append(f"{reason}@{turn_obj.turn_id}")
            hold_target = "VAL " + " | ".join(parts)

        # Summary
        if not rec.resolution_summary or not rec.resolution_summary.strip():
            sum_target = "NULL"
        else:
            clean_sum = " ".join(rec.resolution_summary.replace("|", ";").split())
            sum_target = f"VAL {clean_sum}"

        return {
            "intent_hierarchy": f"{rec.intent}::{rec.sub_intent}",
            "escalation_reasons": esc_target,
            "hold_reasons": hold_target,
            "resolution_status": rec.resolution_status,
            "resolution_summary": sum_target,
            "language_and_sentiment": f"{rec.language}::{rec.sentiment_trajectory}",
        }

    def explode_record(self, rec: AnnotatedTranscriptRecord) -> list[dict[str, Any]]:
        """Explodes 1 transcript into 6 slot-level SFT training examples."""
        norm = normalize_transcript(rec.turns, transcript_id=rec.transcript_id)
        targets = self.format_slot_targets(rec)
        rows: list[dict[str, Any]] = []

        for slot_name in SLOT_NAMES:
            target = targets[slot_name]
            messages = self.prompt_builder.build_chat_messages(
                transcript=norm,
                slot_name=slot_name,
                target_completion=target,
            )
            raw_prompt = self.prompt_builder.build_raw_completion_prompt(
                transcript=norm,
                slot_name=slot_name,
            )
            rows.append(
                {
                    "id": f"{rec.transcript_id}__{slot_name}",
                    "transcript_id": rec.transcript_id,
                    "language": rec.language,
                    "slot_name": slot_name,
                    "is_null": target == "NULL",
                    "target": target,
                    "messages": messages,
                    "formatted_text": f"{raw_prompt}{target}<|im_end|>",
                }
            )
        return rows

    def export_sft_jsonl(
        self,
        records: list[AnnotatedTranscriptRecord],
        output_path: str | Path,
    ) -> dict[str, Any]:
        """Writes exploded slot SFT JSONL and returns dataset health & NULL-balance stats."""
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        total_rows = 0
        null_counts: dict[str, int] = {s: 0 for s in SLOT_NAMES}
        lang_counts: dict[str, int] = {}

        with out_file.open("w", encoding="utf-8") as fh:
            for rec in records:
                lang_counts[rec.language] = lang_counts.get(rec.language, 0) + 1
                for row in self.explode_record(rec):
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    total_rows += 1
                    if row["is_null"]:
                        null_counts[row["slot_name"]] += 1

        n_tx = max(len(records), 1)
        return {
            "num_transcripts": len(records),
            "num_slot_examples": total_rows,
            "language_distribution": lang_counts,
            "slot_null_rates": {
                s: round(null_counts[s] / n_tx, 3) for s in SLOT_NAMES
            },
        }
