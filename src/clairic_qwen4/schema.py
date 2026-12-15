"""Typed Clairic-style output schemas and hierarchical taxonomy loader."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Generic, Optional, TypeVar
import yaml

T = TypeVar("T")


@dataclass
class AnchoredEvent:
    """An extracted event (e.g. hold or escalation) grounded to a specific transcript turn."""

    reason: str
    turn_id: Optional[str] = None
    speaker: Optional[str] = None
    evidence_quote: Optional[str] = None


@dataclass
class IntentHierarchy:
    """Coupled hierarchical intent::sub_intent pair."""

    intent: str
    sub_intent: str

    @property
    def canonical(self) -> str:
        return f"{self.intent}::{self.sub_intent}"


@dataclass
class TypedField(Generic[T]):
    """Clairic-style typed extraction container with calibrated p_null and confidence.

    If `p_null >= null_threshold` (for nullable slots), `value` resolves to `None` while
    `guess` preserves what the model would have extracted if forced.
    """

    value: Optional[T]
    p_null: float
    confidence: float
    guess: Optional[T] = None
    needs_human_review: bool = False
    raw_slot_output: str = ""

    @property
    def is_null(self) -> bool:
        return self.value is None


@dataclass
class TranscriptExtractionResult:
    """Complete System-One extraction payload for a contact-center call or chat transcript."""

    transcript_id: str
    detected_language: TypedField[str]
    intent_hierarchy: TypedField[IntentHierarchy]
    escalation_reasons: TypedField[list[AnchoredEvent]]
    hold_reasons: TypedField[list[AnchoredEvent]]
    resolution_status: TypedField[str]
    resolution_summary: TypedField[str]
    sentiment_trajectory: TypedField[str]
    turn_count: int
    route_to_human_qa: bool
    qa_routing_reasons: list[str] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


@dataclass
class Taxonomy:
    """Hierarchical contact-center taxonomy loaded from YAML."""

    supported_languages: list[str]
    intents: dict[str, list[str]]
    escalation_reasons: list[str]
    hold_reasons: list[str]
    resolution_statuses: list[str]
    sentiment_trajectories: list[str]
    default_null_threshold: float = 0.50
    human_review_confidence_min: float = 0.72
    max_resolution_summary_tokens: int = 32

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Taxonomy":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        thresholds = data.get("thresholds", {})
        intents = {str(k): [str(v) for v in vals] for k, vals in data["intents"].items()}
        if not intents:
            raise ValueError("Taxonomy must define at least one intent -> sub_intent mapping.")
        return cls(
            supported_languages=[str(x) for x in data["supported_languages"]],
            intents=intents,
            escalation_reasons=[str(x) for x in data["escalation_reasons"]],
            hold_reasons=[str(x) for x in data["hold_reasons"]],
            resolution_statuses=[str(x) for x in data["resolution_statuses"]],
            sentiment_trajectories=[str(x) for x in data["sentiment_trajectories"]],
            default_null_threshold=float(thresholds.get("default_null_threshold", 0.50)),
            human_review_confidence_min=float(thresholds.get("human_review_confidence_min", 0.72)),
            max_resolution_summary_tokens=int(thresholds.get("max_resolution_summary_tokens", 32)),
        )

    def all_intent_pairs(self) -> list[str]:
        pairs: list[str] = []
        for intent, subs in self.intents.items():
            for sub in subs:
                pairs.append(f"{intent}::{sub}")
        return pairs

    def is_valid_intent_pair(self, intent: str, sub_intent: str) -> bool:
        return intent in self.intents and sub_intent in self.intents[intent]
