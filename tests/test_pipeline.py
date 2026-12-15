"""End-to-end unit & integration tests for Clairic-Qwen4 multilingual transcript extraction."""

from __future__ import annotations

from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clairic_qwen4 import (  # noqa: E402
    AnnotatedTranscriptRecord,
    CalibrationStore,
    ClairicQwen4Engine,
    MockSlotBackend,
    RawSlotResponse,
    SLOT_NAMES,
    SlotCalibrator,
    SlotDatasetBuilder,
    SlotGrammarCompiler,
    SlotPromptBuilder,
    Taxonomy,
    normalize_transcript,
)


class TestClairicQwen4Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.taxonomy = Taxonomy.from_yaml(ROOT / "configs/taxonomy.yaml")

    def test_multilingual_turn_normalization_and_script_hints(self) -> None:
        # Hindi Devanagari
        hi_tx = normalize_transcript(
            "00:05 ग्राहक: मेरा केवाईसी पेंडिंग है।\n00:11 एजेंट: कृपया एक मिनट होल्ड पर रहें।",
            transcript_id="hi_1",
        )
        self.assertEqual(len(hi_tx.turns), 2)
        self.assertEqual(hi_tx.turns[0].turn_id, "T01")
        self.assertEqual(hi_tx.turns[0].speaker, "CUSTOMER")
        self.assertEqual(hi_tx.turns[1].speaker, "AGENT")
        self.assertEqual(hi_tx.script_hint, "hi")
        self.assertIsNotNone(hi_tx.get_turn("@T02"))
        self.assertIsNotNone(hi_tx.get_turn("T2"))

        # Spanish
        es_tx = normalize_transcript(
            "Cliente: Hola, necesito ayuda con mi reembolso y mi factura.\nAsesora: Por favor espera un minuto.",
            transcript_id="es_1",
        )
        self.assertEqual(es_tx.turns[0].speaker, "CUSTOMER")
        self.assertEqual(es_tx.turns[1].speaker, "AGENT")
        self.assertEqual(es_tx.script_hint, "es")

        # Hinglish
        hinglish_tx = normalize_transcript(
            "Customer: Bhai mera paisa abhi tak nahi aaya.\nAgent: Ek second rukiye main check kar raha hoon.",
            transcript_id="hl_1",
        )
        self.assertEqual(hinglish_tx.script_hint, "hi_latn")

    def test_coupled_hierarchical_grammar_prevents_mismatch(self) -> None:
        compiler = SlotGrammarCompiler(self.taxonomy)
        intent_constraint = compiler.get("intent_hierarchy")

        # Valid pair passes
        self.assertIsNotNone(
            re.match(intent_constraint.regex, "billing_and_payments::refund_delayed")
        )
        # Cross-branch invalid pair (`billing` intent + `technical` sub_intent) MUST fail!
        self.assertIsNone(
            re.match(intent_constraint.regex, "billing_and_payments::app_crash_or_bug")
        )

        # Nullable escalation grammar accepts NULL and multi-reason @Txx, rejects invalid format
        esc_constraint = compiler.get("escalation_reasons")
        self.assertIn('"NULL" | "VAL "', esc_constraint.gbnf)
        self.assertIsNotNone(re.match(esc_constraint.regex, "NULL"))
        self.assertIsNotNone(
            re.match(
                esc_constraint.regex,
                "VAL customer_requested_supervisor@T05 | agent_policy_or_authority_limit@T06",
            )
        )
        self.assertIsNone(re.match(esc_constraint.regex, "VAL fake_reason@T05"))

    def test_shared_prefix_byte_identity_and_preclosed_think_tag(self) -> None:
        norm = normalize_transcript("Customer: Hi\nAgent: Hello", transcript_id="tx_pref")
        builder = SlotPromptBuilder(self.taxonomy)
        shared = builder.build_shared_prefix(norm)

        prompts = [builder.build_raw_completion_prompt(norm, s, shared_prefix=shared) for s in SLOT_NAMES]
        for p in prompts:
            self.assertTrue(p.startswith(shared))
            # Pre-closed `<think>\n\n</think>\n` ensures zero CoT leakage on Qwen4
            self.assertTrue(p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n"))

    def test_temperature_calibration_reduces_ece_and_roundtrips(self) -> None:
        import math
        import random

        rng = random.Random(123)
        deltas: list[float] = []
        labels: list[bool] = []
        for _ in range(300):
            true_l = rng.gauss(0.2, 1.2)
            p = 1.0 / (1.0 + math.exp(-true_l))
            labels.append(rng.random() < p)
            deltas.append(true_l * 2.1 + 0.35)  # Overconfident raw logits

        cal = SlotCalibrator(slot_name="hold_reasons")
        metrics = cal.fit_null_gate(deltas, labels)
        self.assertLess(metrics["ece_after"], metrics["ece_before"])
        self.assertGreater(cal.null_temperature, 1.3)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibration.json"
            store = CalibrationStore({"hold_reasons": cal})
            store.save(path)
            loaded = CalibrationStore.load(path)
            self.assertAlmostEqual(
                loaded.get("hold_reasons").null_temperature, cal.null_temperature
            )

    def test_dataset_builder_explodes_all_six_slots(self) -> None:
        rec = AnnotatedTranscriptRecord(
            transcript_id="tx_ds_1",
            language="es",
            turns=[
                {"speaker": "Cliente", "text": "Me cobraron doble."},
                {"speaker": "Agente", "text": "Un minuto en espera mientras reviso el banco."},
                {"speaker": "Agente", "text": "Listo, reembolso emitido."},
            ],
            intent="billing_and_payments",
            sub_intent="double_charge",
            escalation_reasons=[],
            hold_reasons=[{"reason": "outbound_verification_check", "turn_id": "T02"}],
            resolution_status="resolved",
            resolution_summary="Issued duplicate charge refund",
            sentiment_trajectory="frustrated_to_satisfied",
        )
        ds = SlotDatasetBuilder(self.taxonomy)
        rows = ds.explode_record(rec)
        self.assertEqual(len(rows), 6)
        by_slot = {r["slot_name"]: r for r in rows}
        self.assertTrue(by_slot["escalation_reasons"]["is_null"])
        self.assertEqual(by_slot["escalation_reasons"]["target"], "NULL")
        self.assertEqual(
            by_slot["hold_reasons"]["target"], "VAL outbound_verification_check@T02"
        )

    def test_parallel_engine_warmup_order_null_gate_guess_and_turn_hydration(self) -> None:
        transcript = (
            "[00:02] Customer: Bhai refund nahi aaya, supervisor se baat karao.\n"
            "[00:09] Agent: Ek second screen par dekh raha hoon... refund ARN share kar diya."
        )

        def responder(slot_name: str, _prompt: str) -> RawSlotResponse:
            if slot_name == "resolution_status":
                return RawSlotResponse(slot_name, "resolved", {}, [-0.02])
            if slot_name == "intent_hierarchy":
                return RawSlotResponse(
                    slot_name, "billing_and_payments::refund_delayed", {}, [-0.03, -0.02]
                )
            if slot_name == "escalation_reasons":
                # High certainty NULL (threat de-escalated)
                return RawSlotResponse(
                    slot_name, "NULL", {"NULL": -0.02, "VAL": -4.1}, [-0.02]
                )
            if slot_name == "hold_reasons":
                # Ambiguous case: raw text had a candidate, but p_null > 0.50 suppresses value & keeps guess!
                return RawSlotResponse(
                    slot_name,
                    "VAL crm_or_account_lookup@T02",
                    {"NULL": -0.45, "VAL": -1.05},
                    [-1.05, -0.20],
                )
            if slot_name == "resolution_summary":
                return RawSlotResponse(
                    slot_name,
                    "VAL Shared refund ARN during call",
                    {"VAL": -0.03, "NULL": -3.8},
                    [-0.04, -0.03],
                )
            return RawSlotResponse(
                slot_name, "hi_latn::frustrated_to_satisfied", {}, [-0.03, -0.02]
            )

        mock = MockSlotBackend(responder=responder)
        engine = ClairicQwen4Engine(
            taxonomy=self.taxonomy,
            backend=mock,
            warm_prefix_first=True,
        )
        res = engine.extract(transcript, transcript_id="tx_engine_test")

        # 1. Verify Phase-1 prefix warmup ran `resolution_status` FIRST before the 5 parallel slots
        self.assertEqual(mock.call_order[0], "resolution_status")
        self.assertEqual(set(mock.call_order), set(SLOT_NAMES))

        # 2. Verify Clairic p_null suppression preserved `guess` with hydrated turn quote!
        self.assertIsNone(res.hold_reasons.value)
        self.assertGreater(res.hold_reasons.p_null, 0.50)
        self.assertIsNotNone(res.hold_reasons.guess)
        self.assertEqual(res.hold_reasons.guess[0].turn_id, "T02")
        self.assertIn("ARN share", res.hold_reasons.guess[0].evidence_quote or "")
        self.assertTrue(res.hold_reasons.needs_human_review)
        self.assertTrue(res.route_to_human_qa)


if __name__ == "__main__":
    unittest.main()
