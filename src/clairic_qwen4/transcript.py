"""Multilingual (EN / Hindi Devanagari / Hinglish / Spanish) transcript turn normalizer.

Assigns deterministic `[T01]..[TNN]` turn anchors so parallel extraction slots can ground
hold reasons and escalation events to exact turns without brittle ASR character offsets.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Any, Optional


# Multilingual speaker aliases covering English, Hindi (Devanagari), Hinglish, and Spanish logs
_CUSTOMER_ALIASES = {
    "customer",
    "user",
    "client",
    "caller",
    "cust",
    "cliente",
    "usuario",
    "usuaria",
    "llamante",
    "ग्राहक",
    "कस्टमर",
    "यूजर",
    "grahak",
}

_AGENT_ALIASES = {
    "agent",
    "advisor",
    "representative",
    "rep",
    "support",
    "executive",
    "operator",
    "agente",
    "asesor",
    "asesora",
    "ejecutivo",
    "soporte",
    "एजेंट",
    "सलाहकार",
    "कस्टमर केयर",
    "प्रतीनिधि",
    "प्रतिनिधि",
}

_SYSTEM_ALIASES = {
    "bot",
    "ivr",
    "system",
    "assistant",
    "sistema",
    "बॉत",
    "बॉट",
    "सिस्टम",
}

# Matches optional `[01:23]` or `(00:01:23)` timestamp + Speaker label + `:` or `-`
_LINE_TURN_RE = re.compile(
    r"^\s*(?:[\[\(]?(?P<ts>\d{1,2}:\d{2}(?::\d{2})?)[\]\)]?\s*)?"
    r"(?:\[T\d+\]\s*)?"
    r"(?P<speaker>[A-Za-z\u00C0-\u017F\u0900-\u097F][A-Za-z0-9_\s\u00C0-\u017F\u0900-\u097F]{0,24}?)"
    r"\s*[:\-–]\s*(?P<text>.+?)\s*$"
)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_SPANISH_MARKERS_RE = re.compile(
    r"(?:[áéíóúñ¿¡]|\b(?:hola|gracias|por\s+favor|reembolso|cuenta|factura|ayuda|espera|supervisor|pedido)\b)",
    re.IGNORECASE,
)
_HINGLISH_MARKERS_RE = re.compile(
    r"\b(?:bhai|mera|meri|mere|nahi|nhi|karo|karna|kijiye|rukiye|paisa|paise|kab|kyun|abhi|baat|karao|ho\s+gaya|dikha\s+raha)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TranscriptTurn:
    """Single canonical turn inside a normalized call or chat transcript."""

    turn_id: str  # e.g. "T01", "T14"
    index: int    # 1-based integer index
    speaker: str  # "CUSTOMER" | "AGENT" | "SYSTEM" | normalized label
    text: str
    timestamp: Optional[str] = None


@dataclass
class NormalizedTranscript:
    """Turn-indexed transcript ready for single-prefill parallel-slot extraction."""

    transcript_id: str
    turns: list[TranscriptTurn]
    turn_map: dict[str, TranscriptTurn]
    script_hint: str

    def render_for_prompt(self) -> str:
        """Renders compact deterministic `[T01] SPEAKER: text` block for shared prefix caching."""
        lines: list[str] = []
        for t in self.turns:
            ts_part = f" ({t.timestamp})" if t.timestamp else ""
            lines.append(f"[{t.turn_id}]{ts_part} {t.speaker}: {t.text}")
        return "\n".join(lines)

    def get_turn(self, turn_id: Optional[str]) -> Optional[TranscriptTurn]:
        if not turn_id:
            return None
        cleaned = turn_id.strip().lstrip("@[(").rstrip("])").upper()
        if cleaned in self.turn_map:
            return self.turn_map[cleaned]
        # Handle unpadded e.g. "T6" -> "T06"
        if cleaned.startswith("T") and cleaned[1:].isdigit():
            idx = int(cleaned[1:])
            for k, v in self.turn_map.items():
                if v.index == idx:
                    return v
        return None


def canonicalize_speaker(raw_speaker: str) -> str:
    cleaned = unicodedata.normalize("NFC", raw_speaker).strip()
    lowered = cleaned.lower()
    if lowered in _CUSTOMER_ALIASES or any(lowered.startswith(a + " ") for a in _CUSTOMER_ALIASES):
        return "CUSTOMER"
    if lowered in _AGENT_ALIASES or any(lowered.startswith(a + " ") for a in _AGENT_ALIASES):
        return "AGENT"
    if lowered in _SYSTEM_ALIASES:
        return "SYSTEM"
    return re.sub(r"\s+", "_", cleaned.upper()) or "UNKNOWN"


def estimate_script_hint(full_text: str) -> str:
    """Fast deterministic language/script pre-hint (en | hi | hi_latn | es | mixed)."""
    has_deva = bool(_DEVANAGARI_RE.search(full_text))
    es_hits = len(_SPANISH_MARKERS_RE.findall(full_text))
    hinglish_hits = len(_HINGLISH_MARKERS_RE.findall(full_text))

    active = []
    if has_deva:
        active.append("hi")
    if hinglish_hits >= 2:
        active.append("hi_latn")
    if es_hits >= 2:
        active.append("es")

    if len(active) > 1:
        return "mixed"
    if len(active) == 1:
        return active[0]
    return "en"


def normalize_transcript(
    raw_input: str | list[dict[str, Any]],
    transcript_id: str = "tx_0001",
) -> NormalizedTranscript:
    """Parses raw multiline text or structured message dicts into `[T01]..[TNN]` turns."""
    raw_turns: list[tuple[str, str, Optional[str]]] = []

    if isinstance(raw_input, list):
        for item in raw_input:
            speaker = canonicalize_speaker(str(item.get("speaker") or item.get("role") or "UNKNOWN"))
            text = unicodedata.normalize("NFC", str(item.get("text") or item.get("content") or "")).strip()
            ts = item.get("timestamp")
            if text:
                raw_turns.append((speaker, re.sub(r"\s+", " ", text), str(ts) if ts else None))
    elif isinstance(raw_input, str):
        normalized_text = unicodedata.normalize("NFC", raw_input)
        for line in normalized_text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            m = _LINE_TURN_RE.match(stripped)
            if m:
                speaker = canonicalize_speaker(m.group("speaker"))
                text = re.sub(r"\s+", " ", m.group("text")).strip()
                ts = m.group("ts")
                raw_turns.append((speaker, text, ts))
            elif raw_turns:
                # Continuation line of previous utterance
                prev_spk, prev_txt, prev_ts = raw_turns[-1]
                raw_turns[-1] = (prev_spk, f"{prev_txt} {stripped}", prev_ts)
            else:
                raw_turns.append(("UNKNOWN", stripped, None))
    else:
        raise TypeError(f"Unsupported transcript input type: {type(raw_input)}")

    if not raw_turns:
        raise ValueError("Transcript contains zero non-empty turns.")

    pad_width = max(2, len(str(len(raw_turns))))
    turns: list[TranscriptTurn] = []
    turn_map: dict[str, TranscriptTurn] = {}

    for idx, (speaker, text, ts) in enumerate(raw_turns, start=1):
        tid = f"T{idx:0{pad_width}d}"
        turn = TranscriptTurn(turn_id=tid, index=idx, speaker=speaker, text=text, timestamp=ts)
        turns.append(turn)
        turn_map[tid] = turn

    combined_text = " ".join(t.text for t in turns)
    script_hint = estimate_script_hint(combined_text)
    return NormalizedTranscript(
        transcript_id=transcript_id,
        turns=turns,
        turn_map=turn_map,
        script_hint=script_hint,
    )
