"""Unit tests for public Hugging Face dataset adapters & silver/teacher labeling."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clairic_qwen4 import (  # noqa: E402
    HeuristicSilverLabeler,
    SlotDatasetBuilder,
    Taxonomy,
    TeacherLLMDistiller,
    adapt_hf_rows,
    normalize_transcript,
)


class TestOnlineHuggingFaceIngest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.taxonomy = Taxonomy.from_yaml(ROOT / "configs/taxonomy.yaml")
        cls.labeler = HeuristicSilverLabeler(cls.taxonomy)
        cls.ds_builder = SlotDatasetBuilder(cls.taxonomy)

    def test_grouped_turns_adapter_for_strova_schema(self) -> None:
        rows = [
            {"conversation_id": "c1", "turn_id": 2, "role": "agent", "message": "I issued your refund.", "category": "Billing"},
            {"conversation_id": "c1", "turn_id": 1, "role": "customer", "message": "Where is my refund?", "category": "Billing"},
        ]
        adapted = adapt_hf_rows(rows, adapter="grouped_turns", source_prefix="strova")
        self.assertEqual(len(adapted), 1)
        # Must sort by turn_id ascending
        self.assertEqual(adapted[0]["turns"][0]["text"], "Where is my refund?")
        rec = self.labeler.label_adapted_item(adapted[0])
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec.intent, "billing_and_payments")
        self.assertEqual(rec.sub_intent, "refund_delayed")
        self.assertEqual(rec.resolution_status, "resolved")

    def test_bitext_spanish_adapter_and_intent_mapping(self) -> None:
        rows = [
            {
                "instruction": "Me cobraron dos veces en mi factura de tarjeta Visa.",
                "response": "Pido disculpas, ya emití el reembolso del cobro duplicado. Gracias.",
                "category": "PAYMENT",
                "intent": "double_charge",
            }
        ]
        adapted = adapt_hf_rows(rows, adapter="bitext_pair", source_prefix="bitext_es", default_language="es")
        rec = self.labeler.label_adapted_item(adapted[0])
        assert rec is not None
        self.assertEqual(rec.language, "es")
        self.assertEqual(rec.intent, "billing_and_payments")
        self.assertEqual(rec.sub_intent, "double_charge")
        self.assertEqual(rec.hold_reasons, [])
        self.assertEqual(rec.escalation_reasons, [])
        targets = self.ds_builder.format_slot_targets(rec)
        self.assertEqual(targets["hold_reasons"], "NULL")

    def test_hinglish_hard_negative_filler_and_deescalated_threat_yield_null(self) -> None:
        rows = [
            {
                "messages": [
                    {"role": "user", "content": "Bhai login OTP nahi aa raha, warna supervisor se baat karao!"},
                    {"role": "assistant", "content": "Ek second bhai... SMS route enable kar diya, ab login ho gaya!"},
                ]
            }
        ]
        adapted = adapt_hf_rows(rows, adapter="generic_messages", source_prefix="hl", default_language="hi_latn")
        rec = self.labeler.label_adapted_item(adapted[0])
        assert rec is not None
        self.assertEqual(rec.language, "hi_latn")
        self.assertEqual(rec.intent, "account_and_kyc")
        self.assertEqual(rec.sub_intent, "login_or_otp_failure")
        # Both casual filler ('Ek second bhai... ho gaya') and unconfirmed supervisor threat must stay empty (NULL)!
        self.assertEqual(rec.hold_reasons, [])
        self.assertEqual(rec.escalation_reasons, [])

    def test_aixblock_real_hold_and_l2_escalation_anchoring(self) -> None:
        rows = [
            {
                "transcript": (
                    "Customer: Our production server has a 503 outage.\n"
                    "Agent: Please allow me to place you on hold while telemetry loads due to tool latency.\n"
                    "Agent: Thank you for holding. I am escalating and warm-transferring you to L2 engineering."
                )
            }
        ]
        adapted = adapt_hf_rows(rows, adapter="dialogue_text", source_prefix="aix")
        rec = self.labeler.label_adapted_item(adapted[0])
        assert rec is not None
        self.assertEqual(rec.hold_reasons, [{"reason": "backend_tool_latency_or_outage", "turn_id": "T02"}])
        self.assertEqual(rec.escalation_reasons, [{"reason": "technical_l2_engineering_handoff", "turn_id": "T03"}])
        self.assertEqual(rec.resolution_status, "escalated_pending")

    def test_teacher_prompt_includes_rubric_and_turn_ids(self) -> None:
        distiller = TeacherLLMDistiller(self.taxonomy)
        norm = normalize_transcript("Customer: Hola\nAgent: Un segundito, listo.", transcript_id="t_es")
        prompt = distiller.build_teacher_prompt(norm)
        self.assertIn("[T01] CUSTOMER: Hola", prompt)
        self.assertIn("un segundito", prompt)
        self.assertIn("billing_and_payments::double_charge", prompt)


if __name__ == "__main__":
    unittest.main()
