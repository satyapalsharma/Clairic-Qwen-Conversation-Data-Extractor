"""Online Hugging Face Dataset Normalizers & System-2 -> System-1 Silver-Labeling Pipeline.

Solves two practical problems when training without proprietary company transcripts:
1. Heterogeneous Hugging Face schemas (`NebulaByte`, `AIxBlock`, `strova-ai`, `Bitext Spanish`,
   `datadhara Hinglish`, `colloquial-hinglish`, `datahive Hindi`) are normalized into canonical
   multi-turn `[T01]..[TNN]` `NormalizedTranscript` objects.
2. Public datasets rarely annotate turn-anchored `hold_reasons@Txx`, `escalation_reasons@Txx`,
   and hard-negative conversational fillers. We provide BOTH:
   - `HeuristicSilverLabeler`: Zero-cost multilingual metadata + turn-level pattern labeler
     (recognizes real holds vs casual fillers like "ek second" / "un segundito" / "one sec",
     and real escalations vs de-escalated threats across EN / HI / Hinglish / ES).
   - `TeacherLLMDistiller`: System-2 -> System-1 teacher annotator (& optional EN -> Hindi /
     Hinglish / Spanish multi-turn call expander) compatible with any OpenAI-compatible endpoint
     (including self-distillation from `Qwen4-35B-A3B` in `reasoning_effort="high"` mode on Colab G4!).
"""

from __future__ import annotations

import ast
from collections import defaultdict
import json
import random
import re
from typing import Any, Iterable, Optional
import urllib.request

from .dataset_builder import AnnotatedTranscriptRecord
from .schema import Taxonomy
from .transcript import NormalizedTranscript, estimate_script_hint, normalize_transcript


# ---------------------------------------------------------------------------
# 1. Schema Adapters for Heterogeneous Hugging Face Datasets
# ---------------------------------------------------------------------------

_DIALOGUE_KEYS = (
    "conversation",
    "conversations",
    "dialogue",
    "transcript",
    "text",
    "script",
    "chat",
    "messages",
)


def adapt_hf_rows(
    rows: Iterable[dict[str, Any]],
    adapter: str,
    source_prefix: str,
    default_language: str = "en",
    max_samples: int = 2500,
) -> list[dict[str, Any]]:
    """Normalizes raw Hugging Face dataset rows into `{transcript_id, turns, language_hint, meta}`."""
    out: list[dict[str, Any]] = []

    if adapter == "grouped_turns":
        # Handles `strova-ai` (conv_id/turn_index/role/text) AND `datadhara` (call_id/turn/speaker/text)
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        meta_by_cid: dict[str, dict[str, Any]] = {}
        for idx, row in enumerate(rows):
            cid = str(
                row.get("conversation_id")
                or row.get("conv_id")
                or row.get("call_id")
                or row.get("dialog_id")
                or f"conv_{idx // 6}"
            )
            # Strip audio columns if present so memory stays tiny
            clean_row = {k: v for k, v in row.items() if k not in ("audio", "audio_file")}
            grouped[cid].append(clean_row)
            if cid not in meta_by_cid:
                meta_by_cid[cid] = {
                    "category": (
                        row.get("category")
                        or row.get("issue_type")
                        or row.get("domain")
                        or row.get("industry")
                    ),
                    "sub_category": (
                        row.get("sub_category")
                        or row.get("sub-category")
                        or row.get("primary_intent")
                        or row.get("intent")
                    ),
                    "sentiment": row.get("sentiment") or row.get("overall_sentiment"),
                    "locale": row.get("locale") or row.get("language"),
                    "outcome": row.get("outcome") or row.get("status"),
                }

        for cid, turn_rows in grouped.items():
            if len(out) >= max_samples:
                break
            turn_rows.sort(
                key=lambda r: int(
                    r.get("turn_id")
                    if r.get("turn_id") is not None
                    else (r.get("turn_index") if r.get("turn_index") is not None else (r.get("turn") or 0))
                )
            )
            turns = []
            for r in turn_rows:
                spk = str(r.get("role") or r.get("speaker") or "UNKNOWN")
                msg = str(r.get("message") or r.get("text") or r.get("content") or "").strip()
                if msg:
                    turns.append({"speaker": spk, "text": msg})
            if len(turns) >= 2:
                lang_override = str(meta_by_cid[cid].get("locale") or default_language).lower()
                if lang_override.startswith("es"):
                    eff_lang = "es"
                elif lang_override.startswith("hi") and "lat" in lang_override:
                    eff_lang = "hi_latn"
                elif lang_override == "hi":
                    eff_lang = "hi"
                else:
                    eff_lang = default_language
                out.append(
                    {
                        "transcript_id": f"{source_prefix}_{cid}",
                        "turns": turns,
                        "default_language": eff_lang,
                        "meta": meta_by_cid[cid],
                    }
                )
        return out

    for idx, row in enumerate(rows):
        if len(out) >= max_samples:
            break
        tid = f"{source_prefix}_{idx:06d}"
        meta = {
            "category": (
                row.get("category")
                or row.get("issue_area")
                or row.get("issue_category")
                or row.get("area")
                or row.get("domain")
            ),
            "sub_category": (
                row.get("sub_category")
                or row.get("issue_sub_category")
                or row.get("sub-category")
                or row.get("intent")
                or row.get("topic")
            ),
            "sentiment": row.get("sentiment") or row.get("customer_sentiment"),
        }

        if adapter == "asr_words_or_text":
            # Handles `AIxBlock/92k-real-world-call-center-scripts-english`
            raw_txt = str(row.get("text") or "").strip()
            if not raw_txt:
                continue
            if ":" in raw_txt[:40]:
                out.append({"transcript_id": tid, "turns": raw_txt, "default_language": default_language, "meta": meta})
            else:
                # Chunk continuous ASR stream into alternating turns by sentence boundaries (~2 sentences/turn)
                sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", raw_txt) if s.strip()]
                turns = []
                for s_idx in range(0, min(len(sents), 24), 2):
                    chunk = " ".join(sents[s_idx : s_idx + 2])
                    spk = "AGENT" if (s_idx // 2) % 2 == 0 else "CUSTOMER"
                    turns.append({"speaker": spk, "text": chunk})
                if len(turns) >= 2:
                    out.append({"transcript_id": tid, "turns": turns, "default_language": default_language, "meta": meta})
            continue

        if adapter == "bitext_pair":
            user_txt = str(row.get("instruction") or row.get("utterance") or row.get("input") or "").strip()
            agent_txt = str(row.get("response") or row.get("output") or "").strip()
            if user_txt and agent_txt:
                out.append(
                    {
                        "transcript_id": tid,
                        "turns": [
                            {"speaker": "Customer", "text": user_txt},
                            {"speaker": "Agent", "text": agent_txt},
                        ],
                        "default_language": default_language,
                        "meta": meta,
                    }
                )
            continue

        # Generic dialogue / messages / NebulaByte / AIxBlock / Hinglish handlers
        payload: Any = None
        for key in _DIALOGUE_KEYS:
            if key in row and row[key]:
                payload = row[key]
                break

        if payload is None and "instruction" in row and "response" in row:
            payload = [
                {"speaker": "Customer", "text": str(row["instruction"])},
                {"speaker": "Agent", "text": str(row["response"])},
            ]

        if isinstance(payload, str) and payload.lstrip().startswith("["):
            # Handle stringified Python/JSON list e.g. `ankitdhiman/colloquial-hinglish-conversations`
            try:
                payload = json.loads(payload)
            except Exception:
                try:
                    payload = ast.literal_eval(payload)
                except Exception:
                    pass

        if isinstance(payload, list):
            turns = []
            for item in payload:
                if isinstance(item, dict):
                    spk = str(
                        item.get("speaker")
                        or item.get("role")
                        or item.get("from")
                        or "UNKNOWN"
                    )
                    if spk.lower() in ("human", "user"):
                        spk = "Customer"
                    elif spk.lower() in ("gpt", "assistant", "bot"):
                        spk = "Agent"
                    txt = str(
                        item.get("text")
                        or item.get("content")
                        or item.get("value")
                        or item.get("message")
                        or ""
                    ).strip()
                    if txt:
                        turns.append({"speaker": spk, "text": txt})
                elif isinstance(item, str) and item.strip():
                    turns.append({"speaker": "UNKNOWN", "text": item.strip()})
            if turns:
                out.append(
                    {
                        "transcript_id": tid,
                        "turns": turns,
                        "default_language": default_language,
                        "meta": meta,
                    }
                )
        elif isinstance(payload, str) and payload.strip():
            out.append(
                {
                    "transcript_id": tid,
                    "turns": payload.strip(),
                    "default_language": default_language,
                    "meta": meta,
                }
            )

    return out


# ---------------------------------------------------------------------------
# 2. Multilingual Heuristic + Metadata Silver Labeler (Zero API Cost)
# ---------------------------------------------------------------------------

# Maps common public-dataset category/intent keywords (Bitext, NebulaByte, Strova, ABCD)
# into our canonical `configs/taxonomy.yaml` `intent::sub_intent` pairs!
_INTENT_KEYWORD_RULES: list[tuple[re.Pattern[str], tuple[str, str]]] = [
    (re.compile(r"double.?charg|duplicate.?charg|cobraron\s+dos\s+veces|cobro\s+duplicado|do\s+baar\s+kat", re.I), ("billing_and_payments", "double_charge")),
    (re.compile(r"refund|reembolso|devoluci[oó]n\s+de\s+dinero|रिफंड|paisa\s+wapas|paise\s+nahi\s+aaye", re.I), ("billing_and_payments", "refund_delayed")),
    (re.compile(r"unrecognized|unauthorized|unknown\s+charge|cargo\s+no\s+reconocido", re.I), ("billing_and_payments", "unrecognized_charge")),
    (re.compile(r"invoice|receipt|factura|बिल|रसीद", re.I), ("billing_and_payments", "invoice_or_receipt_request")),
    (re.compile(r"payment\s+fail|declined|pago\s+fall|पेमेंट\s+फेल", re.I), ("billing_and_payments", "payment_failed")),
    (re.compile(r"emi|installment|cuota|किस्त", re.I), ("billing_and_payments", "EMI_or_installment_issue")),
    (re.compile(r"\bkyc\b|aadhaar|pan\s+card|केवाईसी|आधार|पैन", re.I), ("account_and_kyc", "kyc_verification_pending")),
    (re.compile(r"\botp\b|login|sign\s*in|iniciar\s+sesi[oó]n|लॉगिन|ओटीपी", re.I), ("account_and_kyc", "login_or_otp_failure")),
    (re.compile(r"locked|suspended|blocked\s+account|cuenta\s+bloqueada|अकाउंट\s+ब्लॉक", re.I), ("account_and_kyc", "account_locked_or_suspended")),
    (re.compile(r"password|reset\s+pin|contrase[ñn]a|पासवर्ड", re.I), ("account_and_kyc", "password_or_pin_reset")),
    (re.compile(r"profile|change\s+email|update\s+phone|cambiar\s+correo|actualizar\s+datos", re.I), ("account_and_kyc", "profile_or_contact_update")),
    (re.compile(r"damaged|broken|wrong\s+item|defective|da[ñn]ado|equivocado|टूटा|गलत\s+सामान|kharab", re.I), ("order_and_delivery", "wrong_or_damaged_item")),
    (re.compile(r"cancel\s+(?:my\s+)?order|cancelar\s+pedido|ऑर्डर\s+कैंसिल|order\s+cancel", re.I), ("order_and_delivery", "cancellation_request")),
    (re.compile(r"return\s+pickup|pickup\s+pending|recogida|पिकअप", re.I), ("order_and_delivery", "return_pickup_pending")),
    (re.compile(r"change\s+(?:shipping\s+)?address|direcci[oó]n\s+de\s+entrega|पता\s+बदल", re.I), ("order_and_delivery", "address_or_slot_change")),
    (re.compile(r"delivery|shipping|where\s+is\s+my\s+order|track\s+order|env[ií]o|pedido|डिलीवरी|कब\s+आएगा", re.I), ("order_and_delivery", "delivery_delayed")),
    (re.compile(r"outage|503|downtime|server\s+down|ca[ií]do\s+el\s+servicio", re.I), ("technical_support", "service_outage_or_downtime")),
    (re.compile(r"crash|app\s+bug|error\s+message|falla\s+la\s+app|ऐप\s+क्रैश", re.I), ("technical_support", "app_crash_or_bug")),
    (re.compile(r"wifi|internet\s+slow|speed|connectivity|conexi[oó]n\s+lenta|इंटरनेट\s+स्लो", re.I), ("technical_support", "connectivity_or_speed_issue")),
    (re.compile(r"auto.?renew|cancel\s+subscription|cancelar\s+suscripci[oó]n", re.I), ("subscription_and_plan", "auto_renewal_cancellation")),
    (re.compile(r"coupon|promo|discount|cup[oó]n|descuento|कूपन", re.I), ("subscription_and_plan", "promo_or_coupon_not_applied")),
    (re.compile(r"upgrade|downgrade|change\s+plan|cambiar\s+plan", re.I), ("subscription_and_plan", "plan_upgrade_or_downgrade")),
]

# Explicit hold action markers (excludes casual same-turn fillers when immediate resolution is in same turn!)
_REAL_HOLD_EXPLICIT_RE = re.compile(
    r"(?:place\s+you\s+on\s+hold|put\s+you\s+on\s+hold|thank\s+you\s+for\s+holding|"
    r"hold\s+par\s+rakh|होल्ड\s+पर\s+रख|होल्ड\s+पर\s+रहें|"
    r"ponerlo\s+en\s+espera|ponerla\s+en\s+espera|gracias\s+por\s+esperar\s+en\s+l[ií]nea)",
    re.I,
)
_CASUAL_FILLER_SAME_TURN_RESOLUTION_RE = re.compile(
    r"(?:one\s+sec|just\s+a\s+second|ek\s+second|un\s+segundito).*(?:done|listo|ho\s+gaya|kar\s+diya|applied|enabled)",
    re.I,
)

# Real escalation outcome detector (distinguishes actual transfer/escalation from mere customer threat!)
_AGENT_ESCALATION_CONFIRM_RE = re.compile(
    r"(?:transferring\s+you|escalat(?:ing|ed)|warm[- ]transfer|l2\s+|senior\s+team|supervisor\s+ko\s+case|"
    r"transferir(?:le|lo|te)?|escalar|एस्केलेशन|सीनियर\s+टीम|ट्रांसफर\s+कर)",
    re.I,
)
_SUPERVISOR_ASK_RE = re.compile(
    r"(?:speak\s+(?:to|with)\s+(?:a\s+|your\s+)?(?:supervisor|manager)|"
    r"supervisor\s+se\s+(?:meri\s+)?baat|manager\s+se\s+baat|"
    r"hablar\s+con\s+(?:un\s+|su\s+)?supervisor|सीनियर\s+से\s+बात)",
    re.I,
)
_REPEAT_CONTACT_RE = re.compile(
    r"(?:third\s+time|second\s+time|called\s+twice|do\s+baar\s+(?:call|chat)|तीसरी\s+कॉल|dos\s+veces\s+llam)",
    re.I,
)


class HeuristicSilverLabeler:
    """Zero-API-cost multilingual silver annotator converting raw HF dialogues into 6 Clairic slots."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self.taxonomy = taxonomy

    def label_adapted_item(self, item: dict[str, Any]) -> Optional[AnnotatedTranscriptRecord]:
        try:
            norm = normalize_transcript(item["turns"], transcript_id=item["transcript_id"])
        except ValueError:
            return None

        full_text = " ".join(t.text for t in norm.turns)
        meta = item.get("meta") or {}
        meta_blob = f"{meta.get('category') or ''} {meta.get('sub_category') or ''} {full_text}"

        # 1. Detect Language
        detected_lang = norm.script_hint
        if detected_lang == "en" and item.get("default_language") in self.taxonomy.supported_languages:
            # Respect explicit Spanish/Hinglish dataset tag if script hint stayed Latin default
            if item["default_language"] in ("es", "hi_latn") and detected_lang == "en":
                detected_lang = estimate_script_hint(full_text)
                if detected_lang == "en":
                    detected_lang = item["default_language"]

        # 2. Map Coupled Intent::Sub-Intent
        intent, sub_intent = ("general_inquiry", "policy_or_terms_clarification")
        for pat, pair in _INTENT_KEYWORD_RULES:
            if pat.search(meta_blob):
                if self.taxonomy.is_valid_intent_pair(pair[0], pair[1]):
                    intent, sub_intent = pair
                    break

        # 3. Turn-Anchored Hold Reasons (with Casual Filler Hard-Negative Rejection!)
        hold_reasons: list[dict[str, str]] = []
        for t in norm.turns:
            if t.speaker != "AGENT":
                continue
            if _CASUAL_FILLER_SAME_TURN_RESOLUTION_RE.search(t.text):
                # Hard negative: agent resolved inline in the exact same utterance!
                continue
            if _REAL_HOLD_EXPLICIT_RE.search(t.text):
                low = t.text.lower()
                if any(k in low for k in ("supervisor", "floor", "senior", "sme")):
                    reason = "supervisor_or_sme_consultation"
                elif any(k in low for k in ("latency", "loading", "slow", "freeze")):
                    reason = "backend_tool_latency_or_outage"
                elif any(k in low for k in ("bank", "gateway", "pasarela", "courier", "कूरियर")):
                    reason = "outbound_verification_check"
                elif any(k in low for k in ("policy", "sop", "terms")):
                    reason = "policy_or_sop_verification"
                else:
                    reason = "crm_or_account_lookup"
                # Avoid duplicate consecutive turn tags when "thanks for holding" follows "putting you on hold"
                if "thank you for holding" in low or "shukriya" in low or "धन्यवाद" in low or "gracias por esperar" in low:
                    if hold_reasons:
                        continue
                hold_reasons.append({"reason": reason, "turn_id": t.turn_id})

        # 4. Turn-Anchored Escalation Reasons (Only trigger if escalation actually happened!)
        agent_confirmed_escalation = any(
            t.speaker == "AGENT" and _AGENT_ESCALATION_CONFIRM_RE.search(t.text)
            for t in norm.turns
        )
        escalation_reasons: list[dict[str, str]] = []
        if agent_confirmed_escalation:
            for t in norm.turns:
                if _REPEAT_CONTACT_RE.search(t.text):
                    escalation_reasons.append({"reason": "unresolved_repeat_contact", "turn_id": t.turn_id})
                if _SUPERVISOR_ASK_RE.search(t.text):
                    escalation_reasons.append({"reason": "customer_requested_supervisor", "turn_id": t.turn_id})
                if t.speaker == "AGENT" and any(k in t.text.lower() for k in ("l1", "limit", "authority", "approval")):
                    escalation_reasons.append({"reason": "agent_policy_or_authority_limit", "turn_id": t.turn_id})
                if t.speaker == "AGENT" and any(k in t.text.lower() for k in ("l2", "engineering", "sre", "technical team")):
                    escalation_reasons.append({"reason": "technical_l2_engineering_handoff", "turn_id": t.turn_id})
                if t.speaker == "AGENT" and any(k in t.text.lower() for k in ("spanish", "hindi", "language", "desk")):
                    if "transfer" in t.text.lower():
                        escalation_reasons.append({"reason": "language_or_skill_transfer", "turn_id": t.turn_id})

            if not escalation_reasons:
                # Fallback anchor to the agent turn that initiated the escalation
                for t in reversed(norm.turns):
                    if t.speaker == "AGENT" and _AGENT_ESCALATION_CONFIRM_RE.search(t.text):
                        escalation_reasons.append(
                            {"reason": "technical_l2_engineering_handoff", "turn_id": t.turn_id}
                        )
                        break

        # Deduplicate preserving order (max 3)
        seen_esc: set[tuple[str, str]] = set()
        dedup_esc: list[dict[str, str]] = []
        for e in escalation_reasons:
            key = (e["reason"], e["turn_id"])
            if key not in seen_esc and len(dedup_esc) < 3:
                seen_esc.add(key)
                dedup_esc.append(e)

        # 5. Resolution Status & Concise Summary
        if dedup_esc:
            res_status = "escalated_pending"
        elif any(
            re.search(r"\b(?:tomorrow|callback|24\s+hours|3-5\s+days|कल\s+सुबह|ma[ñn]ana)\b", t.text, re.I)
            for t in norm.turns[-2:]
        ):
            res_status = "callback_or_followup_scheduled"
        elif any(
            re.search(r"\b(?:resolved|done|applied|approved|issued|disabled|धन्यवाद|gracias|thanks|ho\s+gaya)\b", t.text, re.I)
            for t in norm.turns[-2:]
        ):
            res_status = "resolved"
        else:
            res_status = "partially_resolved"

        last_agent_turns = [t.text for t in norm.turns if t.speaker == "AGENT"]
        raw_sum = last_agent_turns[-1] if last_agent_turns else norm.turns[-1].text
        words = raw_sum.replace("|", ";").split()
        short_summary = " ".join(words[:22])
        if len(short_summary) < 6:
            short_summary = f"Handled {intent} ({sub_intent}) with status {res_status}"

        # 6. Sentiment Trajectory
        raw_sent = str(meta.get("sentiment") or "").lower()
        if "neg" in raw_sent or dedup_esc:
            sentiment = "remained_frustrated"
        elif "pos" in raw_sent:
            sentiment = "positive_throughout"
        elif res_status == "resolved" and any(
            re.search(r"\b(?:problem|issue|stuck|error|नहीं|नही|nahi|error|cobraron)\b", norm.turns[0].text, re.I)
            for _ in (0,)
        ):
            sentiment = "frustrated_to_satisfied"
        else:
            sentiment = "neutral_throughout"

        return AnnotatedTranscriptRecord(
            transcript_id=norm.transcript_id,
            language=detected_lang,
            turns=[
                {"speaker": t.speaker, "text": t.text, "timestamp": t.timestamp}
                for t in norm.turns
            ],
            intent=intent,
            sub_intent=sub_intent,
            escalation_reasons=dedup_esc,
            hold_reasons=hold_reasons[:4],
            resolution_status=res_status,
            resolution_summary=short_summary,
            sentiment_trajectory=sentiment,
            notes="silver_heuristic",
        )


# ---------------------------------------------------------------------------
# 3. System-2 Teacher LLM Distiller (OpenAI-Compatible API / Colab G4 Teacher)
# ---------------------------------------------------------------------------

class TeacherLLMDistiller:
    """Uses a System-2 Teacher LLM (e.g. Qwen4-35B-A3B `reasoning_effort='high'`, Gemini, or Qwen4-Max)
    to silver-label raw public transcripts AND optionally transcreate English dialogues into natural
    multi-turn Hindi (Devanagari), Hinglish, and Spanish call transcripts with realistic holds/fillers.
    """

    def __init__(
        self,
        taxonomy: Taxonomy,
        api_base_url: str = "http://127.0.0.1:8001/v1",
        api_key: str = "EMPTY",
        model: str = "Qwen/Qwen4-35B-A3B",
        timeout_sec: float = 60.0,
    ) -> None:
        self.taxonomy = taxonomy
        self.endpoint = api_base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout_sec = timeout_sec

    def build_teacher_prompt(self, norm: NormalizedTranscript) -> str:
        tx = self.taxonomy
        schema_doc = {
            "supported_languages": tx.supported_languages,
            "intent_hierarchy_options": tx.all_intent_pairs(),
            "escalation_reasons": tx.escalation_reasons,
            "hold_reasons": tx.hold_reasons,
            "resolution_statuses": tx.resolution_statuses,
            "sentiment_trajectories": tx.sentiment_trajectories,
        }
        return (
            "Analyze the following turn-indexed contact-center transcript and return ONLY a valid JSON object "
            "with keys: language, intent, sub_intent, escalation_reasons ([{\"reason\": ..., \"turn_id\": \"Txx\"}]), "
            "hold_reasons ([{\"reason\": ..., \"turn_id\": \"Txx\"}]), resolution_status, resolution_summary "
            "(concise English <=22 words), sentiment_trajectory.\n"
            "CRITICAL RUBRIC:\n"
            "1. Casual conversational fillers ('one sec', 'ek second', 'un segundito') where the agent answers "
            "immediately in the same turn are NOT holds -> return hold_reasons: [].\n"
            "2. Customer threats to escalate that were resolved without transfer/escalation -> return escalation_reasons: [].\n"
            f"ALLOWED TAXONOMY:\n{json.dumps(schema_doc, ensure_ascii=False)}\n\n"
            f"TRANSCRIPT ({norm.transcript_id}):\n{norm.render_for_prompt()}"
        )

    def annotate_item(self, item: dict[str, Any]) -> Optional[AnnotatedTranscriptRecord]:
        norm = normalize_transcript(item["turns"], transcript_id=item["transcript_id"])
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are an expert contact-center QA annotation teacher. Output strict JSON only."},
                {"role": "user", "content": self.build_teacher_prompt(norm)},
            ],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        content = body["choices"][0]["message"]["content"]
        if "</think>" in content:
            content = content.split("</think>", 1)[1].strip()
        # Strip optional markdown code fences
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())

        parsed = json.loads(content)
        rec = AnnotatedTranscriptRecord(
            transcript_id=norm.transcript_id,
            language=str(parsed["language"]),
            turns=[
                {"speaker": t.speaker, "text": t.text, "timestamp": t.timestamp}
                for t in norm.turns
            ],
            intent=str(parsed["intent"]),
            sub_intent=str(parsed["sub_intent"]),
            escalation_reasons=list(parsed.get("escalation_reasons") or []),
            hold_reasons=list(parsed.get("hold_reasons") or []),
            resolution_status=str(parsed["resolution_status"]),
            resolution_summary=parsed.get("resolution_summary"),
            sentiment_trajectory=str(parsed["sentiment_trajectory"]),
            notes="teacher_llm_distilled",
        )
        return rec


# ---------------------------------------------------------------------------
# 4. Multilingual Contact-Center Hold / Escalation / Hard-Negative Rebalancer
# ---------------------------------------------------------------------------

_MULTILINGUAL_HOLD_TEMPLATES: dict[str, list[tuple[str, str, str]]] = {
    "en": [
        ("crm_or_account_lookup", "Please allow me to place you on hold for a moment while I pull up your account ledger in CRM.", "Thank you for holding! I have your account details open now."),
        ("policy_or_sop_verification", "Let me put you on a brief hold to double-check the exact refund eligibility policy in our SOP.", "Thanks for staying on hold—I confirmed the policy terms."),
        ("outbound_verification_check", "May I place you on hold for one minute while I check live status with the payment gateway desk?", "Appreciate your patience on hold; the gateway team confirmed the transaction."),
        ("backend_tool_latency_or_outage", "Please bear with me on hold for a minute—our internal admin dashboard is experiencing tool latency.", "Thank you for holding, the tool finally loaded."),
        ("supervisor_or_sme_consultation", "Let me put you on hold briefly so I can consult our floor SME on an exception override.", "Thanks for holding, I spoke with our floor specialist."),
        ("unexplained_long_hold_or_dead_air", "[Hold initiated without stated reason — 2m40s silence on line]", "Sorry for the wait there, I am back on the line."),
    ],
    "es": [
        ("crm_or_account_lookup", "¿Me permite ponerlo en espera un minuto mientras consulto su historial en nuestro sistema CRM?", "Gracias por esperar en línea, ya tengo su expediente abierto."),
        ("policy_or_sop_verification", "Voy a poner la llamada en espera un momento para verificar la política exacta en el manual SOP.", "Gracias por aguardar en espera, ya confirmé la normativa."),
        ("outbound_verification_check", "Permítame dejarlo en espera mientras verifico directamente con la pasarela bancaria y logística.", "Gracias por esperar; el departamento externo ya me confirmó el estado."),
        ("backend_tool_latency_or_outage", "Le pido un minuto en espera por favor, nuestra herramienta interna presenta alta latencia en este momento.", "Disculpe la demora en espera, el sistema ya respondió."),
        ("supervisor_or_sme_consultation", "Voy a ponerlo en espera brevemente para consultar esta excepción con mi supervisor de piso.", "Gracias por esperar, ya validé el caso con el especialista."),
        ("unexplained_long_hold_or_dead_air", "[Llamada puesta en espera sin explicación — 2m30s en silencio]", "Disculpe la espera, ya estoy de vuelta con usted."),
    ],
    "hi_latn": [
        ("crm_or_account_lookup", "Kya main aapka account aur CRM details check karne ke liye call 1 minute hold par rakh sakta hoon?", "Hold par rehne ke liye shukriya, maine aapki details open kar li hain."),
        ("policy_or_sop_verification", "Sir main SOP policy rules verify karne ke liye ek minute call hold par rakh raha hoon.", "Thanks hold par rehne ke liye, maine policy check kar li hai."),
        ("outbound_verification_check", "Main courier aur bank gateway team se live status check karne ke liye line hold par rakh raha hoon.", "Hold ke liye shukriya, backend partner se confirmation mil gaya hai."),
        ("backend_tool_latency_or_outage", "Thoda hold par rahiye please, hamara internal CRM dashboard abhi slow chal raha hai aur load ho raha hai.", "Wait karne ke liye thanks, system ab load ho gaya hai."),
        ("supervisor_or_sme_consultation", "Main floor supervisor se exception approval lene ke liye aapki call ek minute hold par rakh raha hoon.", "Hold par rehne ke liye dhanyavaad, maine senior SME se baat kar li hai."),
        ("unexplained_long_hold_or_dead_air", "[Agent placed call on hold without explanation — 2m45s dead air]", "Sorry wait karwane ke liye, main line par wapas aa gaya hoon."),
    ],
    "hi": [
        ("crm_or_account_lookup", "कृपया एक मिनट होल्ड पर रहें, मैं सीआरएम सिस्टम में आपका अकाउंट विवरण चेक कर रहा हूँ।", "होल्ड पर रहने के लिए धन्यवाद, मैंने आपका रिकॉर्ड देख लिया है।"),
        ("policy_or_sop_verification", "मैं एसओपी पॉलिसी नियम कन्फर्म करने के लिए कॉल को एक मिनट होल्ड पर रख रहा हूँ।", "प्रतीक्षा के लिए धन्यवाद, मैंने पॉलिसी शर्तें जांच ली हैं।"),
        ("outbound_verification_check", "बैंक गेटवे और कूरियर टीम से स्टेटस वेरिफाई करने के लिए मैं कॉल होल्ड पर रख रहा हूँ।", "होल्ड पर रहने के लिए शुक्रिया, पार्टनर टीम से अपडेट मिल गया है।"),
        ("backend_tool_latency_or_outage", "कृपया थोड़ा होल्ड पर रहें, हमारा इंटरनल टूल अभी धीमा चल रहा है और लोड होने में समय ले रहा है।", "इंतज़ार के लिए धन्यवाद, सिस्टम अब खुल गया है।"),
        ("supervisor_or_sme_consultation", "सीनियर सुपरवाइजर से अप्रूवल लेने के लिए मैं आपकी कॉल थोड़ी देर होल्ड पर रख रहा हूँ।", "होल्ड पर रहने के लिए धन्यवाद, मैंने सीनियर टीम से सलाह ले ली है।"),
        ("unexplained_long_hold_or_dead_air", "[बिना कारण बताए कॉल 3 मिनट होल्ड पर रखी गई]", "क्षमा करें प्रतीक्षा के लिए, अब मैं लाइन पर हूँ।"),
    ],
}

_MULTILINGUAL_HARD_NEG_FILLERS: dict[str, str] = {
    "en": "Give me just one second right here on screen... got it! ",
    "es": "Dame un segundito aquí mismo en pantalla... ¡listo! ",
    "hi_latn": "Ek second bhai abhi screen par dekh raha hoon... haan ho gaya! ",
    "hi": "बस एक सेकंड जी अभी स्क्रीन पर देख रहा हूँ... जी हो गया! ",
}

_MULTILINGUAL_ESCALATIONS: dict[str, list[tuple[str, str, str]]] = {
    "en": [
        ("customer_requested_supervisor", "This is unacceptable, please connect me to your supervisor right now!", "Understood, I am escalating your ticket and warm-transferring you to my floor supervisor now."),
        ("agent_policy_or_authority_limit", "Can you approve the full override immediately?", "This amount exceeds my L1 authority limit, so I am escalating and transferring your case to our L2 billing specialist."),
        ("unresolved_repeat_contact", "I have already called three times this week about this exact issue!", "I sincerely apologize for the repeat contacts; I am escalating your case to our senior priority resolution desk right now."),
        ("technical_l2_engineering_handoff", "The error persists even after resetting everything.", "This requires backend logs investigation, so I am escalating and handing this off to our L2 engineering team."),
    ],
    "es": [
        ("customer_requested_supervisor", "¡Esto no me sirve, quiero hablar con un supervisor ahora mismo!", "Entendido, en este momento escalo su caso y lo transfiero con mi supervisor de área."),
        ("agent_policy_or_authority_limit", "¿Puede autorizar el monto completo hoy mismo?", "Ese importe supera mi límite de autorización L1; voy a escalar y transferir su solicitud al nivel L2 especializado."),
        ("unresolved_repeat_contact", "¡Ya es la tercera vez que llamo esta semana sin solución!", "Lamento mucho las llamadas repetidas; estoy escalando su caso directamente al equipo senior de resolución prioritaria."),
        ("technical_l2_engineering_handoff", "Sigue apareciendo el mismo fallo técnico en producción.", "Esto requiere revisión de ingeniería L2; estoy escalando y transfiriendo su ticket al equipo técnico avanzado."),
    ],
    "hi_latn": [
        ("customer_requested_supervisor", "Yaar aise kaam nahi chalega, abhi apne supervisor se meri baat karao!", "Bilkul sir, main aapka case escalate karke abhi floor supervisor ko call transfer kar raha hoon."),
        ("agent_policy_or_authority_limit", "Bhai poora waiver abhi approve kar do na.", "Sir ye amount mere L1 policy limit se upar hai, isliye main L2 specialist team ko case escalate aur transfer kar raha hoon."),
        ("unresolved_repeat_contact", "Main is hafte mein teesri baar call kar raha hoon par abhi tak solve nahi hua!", "Bar-bar call karne ki pareshani ke liye sorry sir, main turant senior escalation desk ko aapki call transfer kar raha hoon."),
        ("technical_l2_engineering_handoff", "Sab try kar liya bhai phir bhi backend error aa raha hai.", "Ismein backend bug lag raha hai, main L2 engineering team ko ticket escalate aur handoff kar raha hoon."),
    ],
    "hi": [
        ("customer_requested_supervisor", "मुझे अभी आपके सीनियर सुपरवाइजर से बात करनी है, तुरंत कॉल जोड़िए!", "जी बिल्कुल, मैं आपका केस एस्केलेट करके अभी सीनियर सुपरवाइजर को कॉल ट्रांसफर कर रहा हूँ।"),
        ("agent_policy_or_authority_limit", "कृपया पूरा रिफंड अभी अप्रूव कर दीजिए।", "यह राशि मेरी L1 पॉलिसी लिमिट से अधिक है, इसलिए मैं इसे L2 स्पेशलिस्ट टीम को एस्केलेट और ट्रांसफर कर रहा हूँ।"),
        ("unresolved_repeat_contact", "यह इस हफ्ते मेरी तीसरी कॉल है और अभी तक कोई समाधान नहीं मिला!", "बार-बार कॉल करने की असुविधा के लिए खेद है, मैं तुरंत सीनियर प्रायोरिटी टीम को केस एस्केलेट कर रहा हूँ।"),
        ("technical_l2_engineering_handoff", "ऐप रीइंस्टॉल करने के बाद भी सर्वर एरर आ रहा है।", "इसकी जांच के लिए मैं आपका केस L2 इंजीनियरिंग टीम को एस्केलेट और ट्रांसफर कर रहा हूँ।"),
    ],
}


def rebalance_call_center_events(
    records: list[AnnotatedTranscriptRecord],
    seed: int = 3407,
    hold_inject_prob: float = 0.42,
    filler_hard_neg_prob: float = 0.18,
    escalation_inject_prob: float = 0.34,
) -> list[AnnotatedTranscriptRecord]:
    """Balances public chat-heavy datasets so `hold_reasons` & `escalation_reasons` learn sharp
    calibrated `p_null` boundaries across real `@Txx` events AND casual-filler hard negatives.
    """
    rng = random.Random(seed)
    balanced: list[AnnotatedTranscriptRecord] = []

    for rec in records:
        # Leave golden seed examples untouched
        if rec.transcript_id.startswith("tx_"):
            balanced.append(rec)
            continue

        lang_key = rec.language if rec.language in ("en", "es", "hi_latn", "hi") else "en"
        norm = normalize_transcript(rec.turns, transcript_id=rec.transcript_id)
        turns = [{"speaker": t.speaker, "text": t.text, "timestamp": t.timestamp} for t in norm.turns]
        holds = list(rec.hold_reasons)
        escs = list(rec.escalation_reasons)
        res_status = rec.resolution_status
        res_summary = rec.resolution_summary
        sentiment = rec.sentiment_trajectory

        # 1. Inject realistic domain-native hold turn pair OR casual filler hard-negative
        if not holds and len(turns) >= 2:
            roll = rng.random()
            if roll < hold_inject_prob:
                h_reason, h_ask, h_resume = rng.choice(_MULTILINGUAL_HOLD_TEMPLATES[lang_key])
                # Insert right after first customer turn (becomes T02 if T01 was customer)
                insert_idx = 1
                for idx, t in enumerate(turns):
                    if t["speaker"] == "CUSTOMER":
                        insert_idx = idx + 1
                        break
                turns.insert(insert_idx, {"speaker": "AGENT", "text": h_ask, "timestamp": None})
                turns.insert(insert_idx + 1, {"speaker": "AGENT", "text": h_resume, "timestamp": None})
                pad = max(2, len(str(len(turns) + 2)))
                holds = [{"reason": h_reason, "turn_id": f"T{insert_idx + 1:0{pad}d}"}]
            elif roll < hold_inject_prob + filler_hard_neg_prob:
                # Prepend casual conversational filler to an existing AGENT turn while keeping holds = [] (NULL)!
                filler = _MULTILINGUAL_HARD_NEG_FILLERS[lang_key]
                for t in turns:
                    if t["speaker"] == "AGENT":
                        t["text"] = filler + t["text"]
                        break

        # 2. Inject realistic escalation exchange on a subset of unescalated calls
        if not escs and rng.random() < escalation_inject_prob:
            e_reason, cust_line, agent_line = rng.choice(_MULTILINGUAL_ESCALATIONS[lang_key])
            turns.append({"speaker": "CUSTOMER", "text": cust_line, "timestamp": None})
            turns.append({"speaker": "AGENT", "text": agent_line, "timestamp": None})
            pad = max(2, len(str(len(turns))))
            anchor_idx = len(turns) - 1 if e_reason in ("customer_requested_supervisor", "unresolved_repeat_contact") else len(turns)
            # Recompute hold turn_id padding if total turns crossed 99
            if holds:
                h_idx = int(holds[0]["turn_id"].lstrip("T"))
                holds[0]["turn_id"] = f"T{h_idx:0{pad}d}"
            escs = [{"reason": e_reason, "turn_id": f"T{anchor_idx:0{pad}d}"}]
            res_status = "escalated_pending"
            res_summary = f"Escalated {rec.intent} ({rec.sub_intent}) due to {e_reason}"
            sentiment = "remained_frustrated"
        elif holds:
            pad = max(2, len(str(len(turns))))
            h_idx = int(holds[0]["turn_id"].lstrip("T"))
            holds[0]["turn_id"] = f"T{h_idx:0{pad}d}"

        balanced.append(
            AnnotatedTranscriptRecord(
                transcript_id=rec.transcript_id,
                language=rec.language,
                turns=turns,
                intent=rec.intent,
                sub_intent=rec.sub_intent,
                escalation_reasons=escs,
                hold_reasons=holds,
                resolution_status=res_status,
                resolution_summary=res_summary,
                sentiment_trajectory=sentiment,
                notes=rec.notes + "+balanced",
            )
        )

    return balanced
