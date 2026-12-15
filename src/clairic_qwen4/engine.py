"""Parallel-Slot System-One Inference Engine for T4/L4 (`llama-server`) and A100/G4 (`vLLM`).

Key architectural mechanics:
1. Two-phase execution (`warm_prefix_first=True`): runs the 1-token `resolution_status` slot first
   so `llama-server` (`--cache-reuse 64`) or `vLLM` (`--enable-prefix-caching`) commits the full
   transcript's Gated-DeltaNet recurrent state + QSA KV cache ONCE, then fans out the remaining
   5 slots concurrently with zero redundant prefill.
2. Exact binary `p_null` gate: extracts step-0 token logprobs of `NULL` vs `VAL` under GBNF /
   xgrammar constraints, applies per-slot `SlotCalibrator` temperature scaling, and preserves
   `guess` whenever `p_null >= null_threshold` caused a value to be suppressed to `None`.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import math
import time
from typing import Any, Callable, Optional, Protocol
import urllib.request

from .calibration import CalibrationStore
from .grammar import SlotConstraint, SlotGrammarCompiler
from .schema import (
    AnchoredEvent,
    IntentHierarchy,
    Taxonomy,
    TranscriptExtractionResult,
    TypedField,
)
from .slots import SLOT_NAMES, SlotOutputParser, SlotPromptBuilder
from .transcript import NormalizedTranscript, normalize_transcript


@dataclass
class RawSlotResponse:
    """Backend-agnostic raw slot generation output including step-0 and sequence logprobs."""

    slot_name: str
    text: str
    step0_top_logprobs: dict[str, float] = field(default_factory=dict)
    sequence_logprobs: list[float] = field(default_factory=list)


class SlotBackend(Protocol):
    """Protocol implemented by `LlamaServerBackend`, `VLLMOpenAIBackend`, and `MockSlotBackend`."""

    async def generate_slot(
        self,
        slot_name: str,
        prompt: str,
        constraint: SlotConstraint,
    ) -> RawSlotResponse: ...


def _post_json_sync(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class LlamaServerBackend:
    """Production T4 (16GB) / L4 (24GB) backend targeting `llama-server` with GGUF + N-gram CPU offload.

    Uses `/completion` with `cache_prompt=True`, per-slot `grammar` (GBNF), and `n_probs=10`
    (`post_sampling_probs=False`) to extract exact `NULL` vs `VAL` logits.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: Optional[str] = None,
        timeout_sec: float = 30.0,
        max_workers: int = 8,
    ) -> None:
        self.endpoint = base_url.rstrip("/") + "/completion"
        self.timeout_sec = timeout_sec
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self._pool = ThreadPoolExecutor(max_workers=max_workers)

    async def generate_slot(
        self,
        slot_name: str,
        prompt: str,
        constraint: SlotConstraint,
    ) -> RawSlotResponse:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": constraint.max_tokens,
            "temperature": 0.0,
            "cache_prompt": True,
            "grammar": constraint.gbnf,
            "n_probs": 10,
            "post_sampling_probs": False,
            "stop": ["<|im_end|>", "<|endoftext|>", "\n"],
        }
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(
            self._pool,
            _post_json_sync,
            self.endpoint,
            payload,
            self.headers,
            self.timeout_sec,
        )
        return self._parse_llama_response(slot_name, data)

    @staticmethod
    def _parse_llama_response(slot_name: str, data: dict[str, Any]) -> RawSlotResponse:
        content = str(data.get("content", ""))
        probs_list = data.get("completion_probabilities") or []

        step0_map: dict[str, float] = {}
        seq_lps: list[float] = []

        for idx, entry in enumerate(probs_list):
            # Modern llama.cpp format: {"token": "...", "logprob": -0.04, "top_logprobs": [...]}
            if "logprob" in entry:
                seq_lps.append(float(entry["logprob"]))
                if idx == 0:
                    for cand in entry.get("top_logprobs") or []:
                        tok = str(cand.get("token", "")).strip()
                        if tok and tok not in step0_map:
                            step0_map[tok] = float(cand["logprob"])
            # Legacy llama.cpp format: {"content": "...", "probs": [{"tok_str": "...", "prob": 0.95}]}
            elif "probs" in entry:
                cands = entry.get("probs") or []
                if cands:
                    top_p = max(float(cands[0].get("prob", 1e-9)), 1e-9)
                    seq_lps.append(math.log(top_p))
                if idx == 0:
                    for cand in cands:
                        tok = str(cand.get("tok_str", "")).strip()
                        p = max(float(cand.get("prob", 1e-9)), 1e-9)
                        if tok and tok not in step0_map:
                            step0_map[tok] = math.log(p)

        return RawSlotResponse(
            slot_name=slot_name,
            text=content,
            step0_top_logprobs=step0_map,
            sequence_logprobs=seq_lps,
        )


class VLLMOpenAIBackend:
    """High-VRAM (A100 / G4 96GB / H100) backend targeting `vLLM` with `xgrammar` + prefix caching."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        model: str = "Qwen/Qwen4-35B-A3B",
        api_key: str = "EMPTY",
        timeout_sec: float = 30.0,
        max_workers: int = 8,
    ) -> None:
        self.endpoint = base_url.rstrip("/") + "/v1/completions"
        self.model = model
        self.timeout_sec = timeout_sec
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        self._pool = ThreadPoolExecutor(max_workers=max_workers)

    async def generate_slot(
        self,
        slot_name: str,
        prompt: str,
        constraint: SlotConstraint,
    ) -> RawSlotResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": constraint.max_tokens,
            "temperature": 0.0,
            "logprobs": 10,
            "stop": ["<|im_end|>", "<|endoftext|>", "\n"],
        }
        if constraint.choices:
            payload["guided_choice"] = constraint.choices
        else:
            payload["guided_regex"] = constraint.regex

        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(
            self._pool,
            _post_json_sync,
            self.endpoint,
            payload,
            self.headers,
            self.timeout_sec,
        )
        choice = (data.get("choices") or [{}])[0]
        text = str(choice.get("text", ""))
        lp_obj = choice.get("logprobs") or {}
        seq_lps = [float(x) for x in (lp_obj.get("token_logprobs") or []) if x is not None]
        top_list = lp_obj.get("top_logprobs") or []
        step0_map: dict[str, float] = {}
        if top_list and isinstance(top_list[0], dict):
            for tok, lp in top_list[0].items():
                cleaned = str(tok).strip()
                if cleaned and cleaned not in step0_map:
                    step0_map[cleaned] = float(lp)

        return RawSlotResponse(
            slot_name=slot_name,
            text=text,
            step0_top_logprobs=step0_map,
            sequence_logprobs=seq_lps,
        )


class MockSlotBackend:
    """Deterministic offline backend simulating `llama-server` outputs & logprobs for testing/CI."""

    def __init__(
        self,
        responder: Optional[Callable[[str, str], RawSlotResponse]] = None,
    ) -> None:
        self.responder = responder
        self.call_order: list[str] = []

    async def generate_slot(
        self,
        slot_name: str,
        prompt: str,
        constraint: SlotConstraint,
    ) -> RawSlotResponse:
        self.call_order.append(slot_name)
        await asyncio.sleep(0.002)
        if self.responder is not None:
            return self.responder(slot_name, prompt)
        raise RuntimeError("MockSlotBackend requires a `responder` callable.")


def _lookup_token_logprob(step0_map: dict[str, float], target_prefix: str) -> Optional[float]:
    if target_prefix in step0_map:
        return step0_map[target_prefix]
    for tok, lp in step0_map.items():
        if tok.startswith(target_prefix):
            return lp
    return None


class ClairicQwen4Engine:
    """Orchestrates single-prefill parallel-slot extraction, null-gating, and QA confidence routing."""

    def __init__(
        self,
        taxonomy: Taxonomy,
        backend: SlotBackend,
        calibration: Optional[CalibrationStore] = None,
        warm_prefix_first: bool = True,
    ) -> None:
        self.taxonomy = taxonomy
        self.backend = backend
        self.grammar_compiler = SlotGrammarCompiler(taxonomy)
        self.prompt_builder = SlotPromptBuilder(taxonomy)
        self.output_parser = SlotOutputParser(taxonomy)
        self.calibration = calibration or CalibrationStore.default_for_slots(SLOT_NAMES)
        self.warm_prefix_first = warm_prefix_first

    async def extract_async(
        self,
        raw_transcript: str | list[dict[str, Any]],
        transcript_id: str = "tx_0001",
        null_threshold: Optional[float] = None,
    ) -> TranscriptExtractionResult:
        t0 = time.perf_counter()
        norm = normalize_transcript(raw_transcript, transcript_id=transcript_id)
        shared_prefix = self.prompt_builder.build_shared_prefix(norm)
        eff_null_thresh = (
            null_threshold
            if null_threshold is not None
            else self.taxonomy.default_null_threshold
        )

        slot_prompts = {
            slot: self.prompt_builder.build_raw_completion_prompt(
                transcript=norm,
                slot_name=slot,
                shared_prefix=shared_prefix,
            )
            for slot in SLOT_NAMES
        }

        raw_responses: dict[str, RawSlotResponse] = {}

        if self.warm_prefix_first:
            # Phase 1: Run fast single-enum `resolution_status` first to populate shared KV/DeltaNet cache
            warm_slot = "resolution_status"
            raw_responses[warm_slot] = await self.backend.generate_slot(
                warm_slot,
                slot_prompts[warm_slot],
                self.grammar_compiler.get(warm_slot),
            )
            # Phase 2: Fan out remaining 5 slots concurrently against the warm prefix cache!
            remaining = [s for s in SLOT_NAMES if s != warm_slot]
            coros = [
                self.backend.generate_slot(s, slot_prompts[s], self.grammar_compiler.get(s))
                for s in remaining
            ]
            results = await asyncio.gather(*coros)
            for res in results:
                raw_responses[res.slot_name] = res
        else:
            coros = [
                self.backend.generate_slot(s, slot_prompts[s], self.grammar_compiler.get(s))
                for s in SLOT_NAMES
            ]
            for res in await asyncio.gather(*coros):
                raw_responses[res.slot_name] = res

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self._assemble_result(norm, raw_responses, eff_null_thresh, elapsed_ms)

    def extract(
        self,
        raw_transcript: str | list[dict[str, Any]],
        transcript_id: str = "tx_0001",
        null_threshold: Optional[float] = None,
    ) -> TranscriptExtractionResult:
        """Synchronous convenience wrapper around `extract_async` (Jupyter/Colab event-loop safe)."""
        coro = self.extract_async(
            raw_transcript=raw_transcript,
            transcript_id=transcript_id,
            null_threshold=null_threshold,
        )
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

    def _build_nullable_field(
        self,
        slot_name: str,
        raw_resp: RawSlotResponse,
        parsed_candidate: Any,
        null_threshold: float,
    ) -> TypedField[Any]:
        cal = self.calibration.get(slot_name)
        cleaned = self.output_parser.clean_raw(raw_resp.text)
        sampled_is_null = cleaned == "NULL" or parsed_candidate is None

        lp_null = _lookup_token_logprob(raw_resp.step0_top_logprobs, "NULL")
        lp_val = _lookup_token_logprob(raw_resp.step0_top_logprobs, "VAL")

        p_null = cal.calibrate_p_null_from_logprobs(
            logprob_null=lp_null,
            logprob_val=lp_val,
            sampled_is_null=sampled_is_null,
        )
        seq_conf = cal.calibrate_sequence_confidence(raw_resp.sequence_logprobs)

        if p_null >= null_threshold or parsed_candidate is None:
            # Clairic behavior: resolve primary value to None, preserve extracted candidate in `guess`!
            conf = p_null if sampled_is_null else round(max(p_null, 1.0 - p_null), 4)
            unmapped_non_null = (parsed_candidate is None) and (cleaned != "NULL") and (p_null < null_threshold)
            needs_review = (0.35 <= p_null <= 0.65) or unmapped_non_null
            return TypedField(
                value=None,
                p_null=p_null,
                confidence=conf,
                guess=parsed_candidate,
                needs_human_review=needs_review,
                raw_slot_output=cleaned,
            )

        effective_conf = round(min(seq_conf, 1.0 - p_null), 4)
        needs_review = effective_conf < self.taxonomy.human_review_confidence_min
        return TypedField(
            value=parsed_candidate,
            p_null=p_null,
            confidence=effective_conf,
            guess=None,
            needs_human_review=needs_review,
            raw_slot_output=cleaned,
        )

    def _build_required_field(
        self,
        slot_name: str,
        raw_resp: RawSlotResponse,
        parsed_value: Any,
    ) -> TypedField[Any]:
        cal = self.calibration.get(slot_name)
        cleaned = self.output_parser.clean_raw(raw_resp.text)
        conf = cal.calibrate_sequence_confidence(raw_resp.sequence_logprobs)
        needs_review = conf < self.taxonomy.human_review_confidence_min
        return TypedField(
            value=parsed_value,
            p_null=0.0,
            confidence=conf,
            guess=None,
            needs_human_review=needs_review,
            raw_slot_output=cleaned,
        )

    def _assemble_result(
        self,
        norm: NormalizedTranscript,
        raw_responses: dict[str, RawSlotResponse],
        null_threshold: float,
        latency_ms: float,
    ) -> TranscriptExtractionResult:
        p = self.output_parser

        # 1. Intent::Sub-Intent
        r_intent = raw_responses["intent_hierarchy"]
        intent_val = p.parse_intent_hierarchy(r_intent.text)
        intent_field = self._build_required_field("intent_hierarchy", r_intent, intent_val)
        if intent_val.intent == "other":
            intent_field.needs_human_review = True

        # 2. Escalation Reasons (Nullable)
        r_esc = raw_responses["escalation_reasons"]
        esc_cand = p.parse_anchored_events(r_esc.text, self.taxonomy.escalation_reasons, norm)
        esc_field = self._build_nullable_field(
            "escalation_reasons", r_esc, esc_cand, null_threshold
        )

        # 3. Hold Reasons (Nullable)
        r_hold = raw_responses["hold_reasons"]
        hold_cand = p.parse_anchored_events(r_hold.text, self.taxonomy.hold_reasons, norm)
        hold_field = self._build_nullable_field(
            "hold_reasons", r_hold, hold_cand, null_threshold
        )

        # 4. Resolution Status
        r_status = raw_responses["resolution_status"]
        status_val = p.parse_resolution_status(r_status.text)
        status_field = self._build_required_field("resolution_status", r_status, status_val)

        # 5. Resolution Summary (Nullable)
        r_sum = raw_responses["resolution_summary"]
        sum_cand = p.parse_resolution_summary(r_sum.text)
        sum_field = self._build_nullable_field(
            "resolution_summary", r_sum, sum_cand, null_threshold
        )

        # 6. Language + Sentiment Trajectory
        r_meta = raw_responses["language_and_sentiment"]
        lang_val, sent_val = p.parse_language_and_sentiment(
            r_meta.text, fallback_lang=norm.script_hint
        )
        lang_field = self._build_required_field("language_and_sentiment", r_meta, lang_val)
        sent_field = self._build_required_field("language_and_sentiment", r_meta, sent_val)

        # Aggregate QA routing telemetry
        qa_reasons: list[str] = []
        for label, fld in (
            ("intent_hierarchy", intent_field),
            ("escalation_reasons", esc_field),
            ("hold_reasons", hold_field),
            ("resolution_status", status_field),
            ("resolution_summary", sum_field),
        ):
            if fld.needs_human_review:
                qa_reasons.append(
                    f"{label} (conf={fld.confidence:.2f}, p_null={fld.p_null:.2f})"
                )

        return TranscriptExtractionResult(
            transcript_id=norm.transcript_id,
            detected_language=lang_field,
            intent_hierarchy=intent_field,
            escalation_reasons=esc_field,
            hold_reasons=hold_field,
            resolution_status=status_field,
            resolution_summary=sum_field,
            sentiment_trajectory=sent_field,
            turn_count=len(norm.turns),
            route_to_human_qa=bool(qa_reasons),
            qa_routing_reasons=qa_reasons,
            latency_ms=latency_ms,
        )
