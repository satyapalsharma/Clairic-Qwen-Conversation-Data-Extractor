"""Automatic GBNF (llama-server) and Regex/Choice (vLLM xgrammar) compiler from Taxonomy.

Design highlight:
For nullable slots (`escalation_reasons`, `hold_reasons`), position 0 is strictly constrained to
either `"NULL"` or `"VAL "` (no shared `<` prefix token!), ensuring step-0 token logprobs directly
yield an uncorrupted binary null-gate probability `p_null`.
"""

from __future__ import annotations

from dataclasses import dataclass
from .schema import Taxonomy


@dataclass(frozen=True)
class SlotConstraint:
    """Compiled grammar and regex constraints for a single parallel extraction slot."""

    slot_name: str
    nullable: bool
    max_tokens: int
    gbnf: str
    regex: str
    choices: list[str] | None = None


def _gbnf_quote(literal: str) -> str:
    escaped = literal.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _gbnf_alt(literals: list[str]) -> str:
    return " | ".join(_gbnf_quote(x) for x in literals)


def _regex_alt(literals: list[str]) -> str:
    import re
    return "(?:" + "|".join(re.escape(x) for x in literals) + ")"


class SlotGrammarCompiler:
    """Compiles a contact-center `Taxonomy` into deterministic per-slot GBNF & xgrammar rules."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self.taxonomy = taxonomy
        self._compiled: dict[str, SlotConstraint] = self._build_all()

    def get(self, slot_name: str) -> SlotConstraint:
        if slot_name not in self._compiled:
            raise KeyError(f"Unknown slot '{slot_name}'. Valid slots: {list(self._compiled)}")
        return self._compiled[slot_name]

    def all_constraints(self) -> dict[str, SlotConstraint]:
        return dict(self._compiled)

    def _build_all(self) -> dict[str, SlotConstraint]:
        tx = self.taxonomy
        out: dict[str, SlotConstraint] = {}

        # 1. Coupled Hierarchical Intent::Sub-Intent Slot
        # Hierarchical rule guarantees every intent can ONLY transition to its valid sub-intents!
        intent_branches_gbnf: list[str] = []
        for intent, subs in tx.intents.items():
            sub_alt = _gbnf_alt(subs)
            intent_branches_gbnf.append(f'{_gbnf_quote(intent + "::")} ({sub_alt})')
        intent_gbnf = "root ::= " + " | ".join(intent_branches_gbnf) + "\n"
        all_pairs = tx.all_intent_pairs()
        out["intent_hierarchy"] = SlotConstraint(
            slot_name="intent_hierarchy",
            nullable=False,
            max_tokens=16,
            gbnf=intent_gbnf,
            regex="^" + _regex_alt(all_pairs) + "$",
            choices=all_pairs,
        )

        # 2. Nullable Escalation Reasons Slot (anchored to @Txx turns, up to 4 reasons)
        esc_alt_gbnf = _gbnf_alt(tx.escalation_reasons)
        esc_gbnf = (
            'root ::= "NULL" | "VAL " event (" | " event){0,3}\n'
            f"event ::= ({esc_alt_gbnf}) turnref\n"
            'turnref ::= "@T" [0-9] [0-9] [0-9]?\n'
        )
        esc_item_re = f"{_regex_alt(tx.escalation_reasons)}@T[0-9]{{2,3}}"
        esc_regex = f"^(?:NULL|VAL {esc_item_re}(?: \\| {esc_item_re}){{0,3}})$"
        out["escalation_reasons"] = SlotConstraint(
            slot_name="escalation_reasons",
            nullable=True,
            max_tokens=40,
            gbnf=esc_gbnf,
            regex=esc_regex,
        )

        # 3. Nullable Hold Reasons Slot (anchored to @Txx turns, up to 5 hold events)
        hold_alt_gbnf = _gbnf_alt(tx.hold_reasons)
        hold_gbnf = (
            'root ::= "NULL" | "VAL " event (" | " event){0,4}\n'
            f"event ::= ({hold_alt_gbnf}) turnref\n"
            'turnref ::= "@T" [0-9] [0-9] [0-9]?\n'
        )
        hold_item_re = f"{_regex_alt(tx.hold_reasons)}@T[0-9]{{2,3}}"
        hold_regex = f"^(?:NULL|VAL {hold_item_re}(?: \\| {hold_item_re}){{0,4}})$"
        out["hold_reasons"] = SlotConstraint(
            slot_name="hold_reasons",
            nullable=True,
            max_tokens=48,
            gbnf=hold_gbnf,
            regex=hold_regex,
        )

        # 4. Single-Enum Resolution Status Slot
        res_gbnf = f"root ::= {_gbnf_alt(tx.resolution_statuses)}\n"
        out["resolution_status"] = SlotConstraint(
            slot_name="resolution_status",
            nullable=False,
            max_tokens=10,
            gbnf=res_gbnf,
            regex="^" + _regex_alt(tx.resolution_statuses) + "$",
            choices=list(tx.resolution_statuses),
        )

        # 5. Nullable Concise Factual Resolution Summary Slot (free text without newlines/pipes)
        sum_gbnf = (
            'root ::= "NULL" | "VAL " summary\n'
            'summary ::= [A-Za-z0-9\u00C0-\u017F\u0900-\u097F₹$€%] '
            '[A-Za-z0-9\u00C0-\u017F\u0900-\u097F₹$€% ,.;:/()\'+-]{4,160}\n'
        )
        sum_regex = r"^(?:NULL|VAL [^\n\r|]{5,165})$"
        out["resolution_summary"] = SlotConstraint(
            slot_name="resolution_summary",
            nullable=True,
            max_tokens=tx.max_resolution_summary_tokens,
            gbnf=sum_gbnf,
            regex=sum_regex,
        )

        # 6. Coupled Language + Sentiment Trajectory Slot (2 metrics in 1 compact 8-token slot!)
        lang_alt = _gbnf_alt(tx.supported_languages)
        sent_alt = _gbnf_alt(tx.sentiment_trajectories)
        meta_choices = [
            f"{lang}::{sent}"
            for lang in tx.supported_languages
            for sent in tx.sentiment_trajectories
        ]
        meta_gbnf = f'root ::= ({lang_alt}) "::" ({sent_alt})\n'
        out["language_and_sentiment"] = SlotConstraint(
            slot_name="language_and_sentiment",
            nullable=False,
            max_tokens=12,
            gbnf=meta_gbnf,
            regex="^" + _regex_alt(meta_choices) + "$",
            choices=meta_choices,
        )

        return out
