"""Parallel Slot Prompt Builder (100% shared transcript prefix) and Output Parser."""

from __future__ import annotations

import re
from typing import Optional

from .schema import AnchoredEvent, IntentHierarchy, Taxonomy
from .transcript import NormalizedTranscript

SLOT_NAMES: tuple[str, ...] = (
    "intent_hierarchy",
    "escalation_reasons",
    "hold_reasons",
    "resolution_status",
    "resolution_summary",
    "language_and_sentiment",
)

SYSTEM_PROMPT = (
    "You are Clairic-Qwen4, a System-One multilingual contact-center extraction engine "
    "supporting English, Hindi (Devanagari), Hinglish, and Spanish. "
    "Operate with zero chain-of-thought and zero conversational prose. "
    "For nullable slots, output exact token NULL when the event did not occur "
    "(e.g., casual conversational fillers like 'ek second' or 'un segundito' without a real hold "
    "are NULL; de-escalated threats without supervisor transfer or ticket escalation are NULL). "
    "Otherwise output strictly formatted slot values anchored to [Txx] turn IDs."
)

_SLOT_SPECS: dict[str, str] = {
    "intent_hierarchy": "Output primary customer intent::sub_intent.",
    "escalation_reasons": "Output NULL or VAL reason@Txx (pipe-separated if multiple).",
    "hold_reasons": "Output NULL or VAL reason@Txx (pipe-separated if multiple).",
    "resolution_status": "Output final resolution status enum.",
    "resolution_summary": "Output NULL or VAL concise factual English action/outcome summary (<=25 words).",
    "language_and_sentiment": "Output transcript language::sentiment_trajectory.",
}

_EVENT_ITEM_RE = re.compile(r"^(?P<reason>[a-zA-Z0-9_]+)@(?P<turn>T\d{2,3})$")


class SlotPromptBuilder:
    """Constructs byte-identical shared transcript prefixes for parallel-slot KV/DeltaNet reuse."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self.taxonomy = taxonomy

    def build_shared_prefix(self, transcript: NormalizedTranscript) -> str:
        """Everything up to `SLOT_QUERY:` is 100% identical across all 6 parallel slots!

        In `llama-server --cache-reuse 64` and `vLLM --enable-prefix-caching`, prefill of the
        entire transcript runs ONCE and all 6 slots fork from the exact same cached state.
        """
        rendered = transcript.render_for_prompt()
        return (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\nTRANSCRIPT_ID: {transcript.transcript_id}\n"
            f"TRANSCRIPT:\n{rendered}\n"
            f"---\n"
        )

    def build_raw_completion_prompt(
        self,
        transcript: NormalizedTranscript,
        slot_name: str,
        shared_prefix: Optional[str] = None,
    ) -> str:
        """Builds full ChatML prompt with pre-closed `<think>\\n\\n</think>\\n` block.

        Pre-closing `<think>\\n\\n</think>\\n` matches Qwen4's `enable_thinking=False` template
        while guaranteeing at the token level that generation begins directly on the slot token!
        """
        if slot_name not in _SLOT_SPECS:
            raise KeyError(f"Unknown slot '{slot_name}'")
        prefix = shared_prefix if shared_prefix is not None else self.build_shared_prefix(transcript)
        spec = _SLOT_SPECS[slot_name]
        return (
            f"{prefix}"
            f"EXTRACT_SLOT: {slot_name} ({spec})<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n"
        )

    def build_chat_messages(
        self,
        transcript: NormalizedTranscript,
        slot_name: str,
        target_completion: Optional[str] = None,
    ) -> list[dict[str, str]]:
        """Builds standard OpenAI/Unsloth/ms-swift chat messages for SFT training or chat APIs."""
        if slot_name not in _SLOT_SPECS:
            raise KeyError(f"Unknown slot '{slot_name}'")
        spec = _SLOT_SPECS[slot_name]
        user_content = (
            f"TRANSCRIPT_ID: {transcript.transcript_id}\n"
            f"TRANSCRIPT:\n{transcript.render_for_prompt()}\n"
            f"---\n"
            f"EXTRACT_SLOT: {slot_name} ({spec})"
        )
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        if target_completion is not None:
            msgs.append({"role": "assistant", "content": target_completion})
        return msgs


class SlotOutputParser:
    """Parses raw slot completions into strongly typed values with turn-level evidence quotes."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self.taxonomy = taxonomy

    @staticmethod
    def clean_raw(raw_text: str) -> str:
        text = raw_text.strip()
        # Strip accidental <think>...</think> if an unpatched endpoint emitted one
        if "</think>" in text:
            text = text.split("</think>", 1)[1].strip()
        for stop_tok in ("<|im_end|>", "<|endoftext|>"):
            if stop_tok in text:
                text = text.split(stop_tok, 1)[0].strip()
        return text

    def parse_intent_hierarchy(self, raw_text: str) -> IntentHierarchy:
        cleaned = self.clean_raw(raw_text)
        if cleaned.startswith("VAL "):
            cleaned = cleaned[4:].strip()
        if "::" in cleaned:
            intent, sub = [p.strip() for p in cleaned.split("::", 1)]
            if self.taxonomy.is_valid_intent_pair(intent, sub):
                return IntentHierarchy(intent=intent, sub_intent=sub)
        return IntentHierarchy(intent="other", sub_intent="unmapped_intent")

    def parse_anchored_events(
        self,
        raw_text: str,
        valid_reasons: list[str],
        transcript: NormalizedTranscript,
    ) -> Optional[list[AnchoredEvent]]:
        cleaned = self.clean_raw(raw_text)
        if not cleaned or cleaned == "NULL":
            return None
        if cleaned.startswith("VAL "):
            cleaned = cleaned[4:].strip()

        valid_set = set(valid_reasons)
        events: list[AnchoredEvent] = []
        for chunk in cleaned.split("|"):
            item = chunk.strip()
            if not item:
                continue
            m = _EVENT_ITEM_RE.match(item)
            if m:
                reason = m.group("reason")
                turn_id = m.group("turn")
            elif "@" in item:
                reason, turn_id = [x.strip() for x in item.split("@", 1)]
            else:
                reason, turn_id = item, None

            if reason not in valid_set:
                continue
            turn_obj = transcript.get_turn(turn_id)
            events.append(
                AnchoredEvent(
                    reason=reason,
                    turn_id=turn_obj.turn_id if turn_obj else turn_id,
                    speaker=turn_obj.speaker if turn_obj else None,
                    evidence_quote=turn_obj.text if turn_obj else None,
                )
            )
        return events if events else None

    def parse_resolution_status(self, raw_text: str) -> str:
        cleaned = self.clean_raw(raw_text)
        if cleaned in self.taxonomy.resolution_statuses:
            return cleaned
        return "unresolved"

    def parse_resolution_summary(self, raw_text: str) -> Optional[str]:
        cleaned = self.clean_raw(raw_text)
        if not cleaned or cleaned == "NULL":
            return None
        if cleaned.startswith("VAL "):
            cleaned = cleaned[4:].strip()
        return cleaned or None

    def parse_language_and_sentiment(self, raw_text: str, fallback_lang: str) -> tuple[str, str]:
        cleaned = self.clean_raw(raw_text)
        if "::" in cleaned:
            lang, sent = [p.strip() for p in cleaned.split("::", 1)]
            valid_lang = lang if lang in self.taxonomy.supported_languages else fallback_lang
            valid_sent = (
                sent
                if sent in self.taxonomy.sentiment_trajectories
                else "neutral_throughout"
            )
            return valid_lang, valid_sent
        return fallback_lang, "neutral_throughout"
