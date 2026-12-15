#!/usr/bin/env python3
"""End-to-End Multilingual Parallel-Slot Extraction Demo CLI.

Runs against a live `llama-server` (T4/L4) or `vLLM` endpoint via `--server-url`,
or runs offline with `--mock` simulating realistic logprobs, calibrated `p_null`,
and Clairic's `value=None` + `guess` preservation on borderline null-gated slots!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clairic_qwen4 import (  # noqa: E402
    CalibrationStore,
    ClairicQwen4Engine,
    LlamaServerBackend,
    MockSlotBackend,
    RawSlotResponse,
    Taxonomy,
    VLLMOpenAIBackend,
)


DEMO_TRANSCRIPTS: dict[str, str] = {
    "hinglish_escalation_call": """
[00:04] Customer: Bhai mera 2499 ka order cancel kiye 10 din ho gaye par refund abhi tak bank me nahi aaya.
[00:11] Agent: Main samajh sakta hoon. Kya main aapka order ID check karne ke liye call 1 minute hold par rakh sakta hoon?
[00:17] Customer: Theek hai jaldi check karo, main pehle bhi do baar chat kar chuka hoon.
[01:28] Agent: Hold par rehne ke liye shukriya. Refund gateway par stuck hai aur amount mere L1 manual limit se upar hai.
[01:36] Customer: Yaar har baar yahi bolte ho, abhi apne supervisor se meri baat karao!
[01:43] Agent: Bilkul sir, floor supervisor se transfer ke liye ek minute hold par rakh raha hoon.
[02:35] Agent: Sir maine L2 billing supervisor ko case escalate kar diya hai instant NEFT payout ke liye.
""".strip(),
    "spanish_filler_borderline_hold": """
[00:03] Cliente: Buenas tardes, intenté usar el cupón NAVIDAD20 al renovar mi plan pero me dio error.
[00:09] Asesora: Dame un segundito aquí mismo en pantalla... listo, ya apliqué el 20% de descuento manualmente a tu factura activa.
[00:18] Cliente: ¡Genial! Ya veo el nuevo monto con descuento en la app. Mil gracias.
""".strip(),
    "hindi_devanagari_kyc": """
[00:05] ग्राहक: नमस्ते, मैंने तीन दिन पहले पैन कार्ड अपलोड किया था लेकिन मेरा केवाईसी अभी भी पेंडिंग दिखा रहा है।
[00:14] एजेंट: नमस्ते जी, मैं अभी आपका केवाईसी पोर्टल चेक करता हूँ, कृपया एक मिनट होल्ड पर रहें।
[01:22] एजेंट: होल्ड पर रहने के लिए धन्यवाद। मिडिल नेम मिसमैच की वजह से ऑटो-चेक रुका था, मैंने मैनुअल वेरिफिकेशन अप्रूव कर दिया है।
[01:32] ग्राहक: बहुत बढ़िया, ऐप में अब वेरिफाइड दिखने लगा। धन्यवाद!
""".strip(),
}


def build_demo_mock_responder(case_key: str):
    """Simulates realistic Qwen4-35B-A3B `llama-server` slot responses & step-0 token logprobs."""

    def responder(slot_name: str, _prompt: str) -> RawSlotResponse:
        if case_key == "hinglish_escalation_call":
            table = {
                "intent_hierarchy": RawSlotResponse(
                    slot_name, "billing_and_payments::refund_delayed", {}, [-0.03, -0.02, -0.01]
                ),
                "escalation_reasons": RawSlotResponse(
                    slot_name,
                    "VAL unresolved_repeat_contact@T03 | agent_policy_or_authority_limit@T04 | customer_requested_supervisor@T05",
                    {"VAL": -0.04, "NULL": -3.25},
                    [-0.04, -0.06, -0.05, -0.03],
                ),
                "hold_reasons": RawSlotResponse(
                    slot_name,
                    "VAL crm_or_account_lookup@T02 | supervisor_or_sme_consultation@T06",
                    {"VAL": -0.03, "NULL": -3.55},
                    [-0.03, -0.05, -0.04],
                ),
                "resolution_status": RawSlotResponse(
                    slot_name, "escalated_pending", {}, [-0.04]
                ),
                "resolution_summary": RawSlotResponse(
                    slot_name,
                    "VAL Stuck INR 2499 refund escalated and transferred to L2 billing supervisor for manual NEFT",
                    {"VAL": -0.02, "NULL": -4.10},
                    [-0.05, -0.06, -0.04],
                ),
                "language_and_sentiment": RawSlotResponse(
                    slot_name, "hi_latn::remained_frustrated", {}, [-0.04, -0.03]
                ),
            }
            return table[slot_name]

        if case_key == "spanish_filler_borderline_hold":
            # Notice `hold_reasons`: simulate a borderline ambiguous conversational filler ("Dame un segundito")
            # where greedy sampled VAL crm_or_account_lookup@T02, yet calibrated p_null > 0.50 suppresses
            # `value` to None while preserving `guess` for audit — classic Clairic behavior!
            table = {
                "intent_hierarchy": RawSlotResponse(
                    slot_name, "subscription_and_plan::promo_or_coupon_not_applied", {}, [-0.05, -0.03]
                ),
                "escalation_reasons": RawSlotResponse(
                    slot_name, "NULL", {"NULL": -0.01, "VAL": -4.60}, [-0.01]
                ),
                "hold_reasons": RawSlotResponse(
                    slot_name,
                    "VAL crm_or_account_lookup@T02",
                    {"NULL": -0.20, "VAL": -1.25},  # NULL has higher probability mass -> p_null > 0.50!
                    [-0.96, -0.35],
                ),
                "resolution_status": RawSlotResponse(
                    slot_name, "resolved", {}, [-0.02]
                ),
                "resolution_summary": RawSlotResponse(
                    slot_name,
                    "VAL Manually applied 20% NAVIDAD20 promo discount to active renewal invoice",
                    {"VAL": -0.02, "NULL": -4.20},
                    [-0.04, -0.05],
                ),
                "language_and_sentiment": RawSlotResponse(
                    slot_name, "es::positive_throughout", {}, [-0.02, -0.02]
                ),
            }
            return table[slot_name]

        # hindi_devanagari_kyc
        table = {
            "intent_hierarchy": RawSlotResponse(
                slot_name, "account_and_kyc::kyc_verification_pending", {}, [-0.03, -0.02]
            ),
            "escalation_reasons": RawSlotResponse(
                slot_name, "NULL", {"NULL": -0.02, "VAL": -3.95}, [-0.02]
            ),
            "hold_reasons": RawSlotResponse(
                slot_name,
                "VAL crm_or_account_lookup@T02",
                {"VAL": -0.05, "NULL": -3.10},
                [-0.05, -0.04],
            ),
            "resolution_status": RawSlotResponse(
                slot_name, "resolved", {}, [-0.03]
            ),
            "resolution_summary": RawSlotResponse(
                slot_name,
                "VAL Manually verified PAN middle-name mismatch and approved pending KYC",
                {"VAL": -0.02, "NULL": -4.05},
                [-0.04, -0.05],
            ),
            "language_and_sentiment": RawSlotResponse(
                slot_name, "hi::positive_throughout", {}, [-0.03, -0.02]
            ),
        }
        return table[slot_name]

    return responder


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Clairic-Qwen4 parallel-slot transcript extraction")
    parser.add_argument("--taxonomy", default=str(ROOT / "configs/taxonomy.yaml"))
    parser.add_argument("--calibration", default=str(ROOT / "configs/calibration.json"))
    parser.add_argument("--backend", choices=["mock", "llama_server", "vllm"], default="mock")
    parser.add_argument("--server-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    taxonomy = Taxonomy.from_yaml(args.taxonomy)
    cal_path = Path(args.calibration)
    cal_store = CalibrationStore.load(cal_path) if cal_path.exists() else None

    for case_id, transcript_text in DEMO_TRANSCRIPTS.items():
        if args.backend == "mock":
            backend = MockSlotBackend(responder=build_demo_mock_responder(case_id))
        elif args.backend == "llama_server":
            backend = LlamaServerBackend(base_url=args.server_url)
        else:
            backend = VLLMOpenAIBackend(base_url=args.server_url)

        engine = ClairicQwen4Engine(
            taxonomy=taxonomy,
            backend=backend,
            calibration=cal_store,
            warm_prefix_first=True,
        )
        result = engine.extract(transcript_text, transcript_id=case_id)
        print("=" * 92)
        print(f"CASE: {case_id}")
        print(result.to_json(indent=2))


if __name__ == "__main__":
    main()
