#!/usr/bin/env python3
"""Generates multilingual (EN, Hindi Devanagari, Hinglish, Spanish) seed transcripts & SFT JSONL.

Includes deliberate hard negatives for Clairic `p_null` calibration:
- Casual conversational fillers ("ek second bhai", "dame un segundito") that are NOT real holds
- De-escalated supervisor threats ("supervisor ko bula dunga") where no actual escalation occurred
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clairic_qwen4 import AnnotatedTranscriptRecord, SlotDatasetBuilder, Taxonomy  # noqa: E402


SEED_RECORDS: list[dict] = [
    {
        "transcript_id": "tx_hinglish_001",
        "language": "hi_latn",
        "intent": "billing_and_payments",
        "sub_intent": "refund_delayed",
        "turns": [
            {"speaker": "Customer", "timestamp": "00:04", "text": "Bhai mera 2499 ka order cancel kiye 10 din ho gaye par refund abhi tak bank me nahi aaya."},
            {"speaker": "Agent", "timestamp": "00:11", "text": "Main samajh sakta hoon aapko pareshani hui. Kya main aapka order ID check karne ke liye call 1 minute hold par rakh sakta hoon?"},
            {"speaker": "Customer", "timestamp": "00:17", "text": "Theek hai jaldi check karo, main pehle bhi do baar chat kar chuka hoon."},
            {"speaker": "Agent", "timestamp": "01:28", "text": "Hold par rehne ke liye shukriya. Payment gateway par refund stuck dikh raha hai aur amount mere L1 manual payout limit se upar hai."},
            {"speaker": "Customer", "timestamp": "01:36", "text": "Yaar har baar yahi bolte ho, abhi apne supervisor se meri baat karao turant!"},
            {"speaker": "Agent", "timestamp": "01:43", "text": "Bilkul sir, main floor supervisor se approval aur transfer ke liye ek baar line hold par rakh raha hoon."},
            {"speaker": "Agent", "timestamp": "02:35", "text": "Sir maine L2 billing supervisor ko case escalate kar diya hai, wo abhi line join kar rahe hain instant NEFT payout ke liye."},
        ],
        "escalation_reasons": [
            {"reason": "unresolved_repeat_contact", "turn_id": "T03"},
            {"reason": "agent_policy_or_authority_limit", "turn_id": "T04"},
            {"reason": "customer_requested_supervisor", "turn_id": "T05"},
        ],
        "hold_reasons": [
            {"reason": "crm_or_account_lookup", "turn_id": "T02"},
            {"reason": "supervisor_or_sme_consultation", "turn_id": "T06"},
        ],
        "resolution_status": "escalated_pending",
        "resolution_summary": "Stuck INR 2499 gateway refund escalated and transferred to L2 billing supervisor for manual NEFT payout",
        "sentiment_trajectory": "remained_frustrated",
        "notes": "Multi-hold + multi-reason escalation in Hinglish",
    },
    {
        "transcript_id": "tx_hinglish_002_hard_neg",
        "language": "hi_latn",
        "intent": "account_and_kyc",
        "sub_intent": "login_or_otp_failure",
        "turns": [
            {"speaker": "Customer", "timestamp": "00:02", "text": "Bhai subah se login OTP nahi aa raha, agar abhi solve nahi hua toh supervisor ko complain kar dunga."},
            {"speaker": "Agent", "timestamp": "00:08", "text": "Ek second bhai abhi screen par dekh raha hoon... haan aapka SMS DND route block tha, maine secondary gateway enable kar diya. Ab try kijiye."},
            {"speaker": "Customer", "timestamp": "00:21", "text": "Arre wah, aa gaya OTP aur login bhi ho gaya! Thanks bhai, koi escalation ki zaroorat nahi."},
            {"speaker": "Agent", "timestamp": "00:26", "text": "Glad ho gaya sir! Have a great day."},
        ],
        "escalation_reasons": [],
        "hold_reasons": [],
        "resolution_status": "resolved",
        "resolution_summary": "Switched SMS OTP route away from blocked DND channel; customer logged in during call",
        "sentiment_trajectory": "frustrated_to_satisfied",
        "notes": "Hard negative: 'ek second bhai' filler is NOT a hold; supervisor threat was de-escalated",
    },
    {
        "transcript_id": "tx_hindi_001",
        "language": "hi",
        "intent": "account_and_kyc",
        "sub_intent": "kyc_verification_pending",
        "turns": [
            {"speaker": "ग्राहक", "timestamp": "00:05", "text": "नमस्ते, मैंने तीन दिन पहले पैन कार्ड और आधार अपलोड किया था लेकिन मेरा केवाईसी अभी भी पेंडिंग दिखा रहा है।"},
            {"speaker": "एजेंट", "timestamp": "00:14", "text": "नमस्ते जी, मैं अभी आपका केवाईसी पोर्टल चेक करता हूँ, कृपया एक मिनट होल्ड पर रहें।"},
            {"speaker": "ग्राहक", "timestamp": "00:18", "text": "जी ठीक है।"},
            {"speaker": "एजेंट", "timestamp": "01:22", "text": "होल्ड पर रहने के लिए धन्यवाद। आपके पैन कार्ड के नाम में मिडिल नेम मिसमैच की वजह से ऑटो-चेक रुका था, मैंने मैनुअल वेरिफिकेशन अप्रूव कर दिया है।"},
            {"speaker": "ग्राहक", "timestamp": "01:32", "text": "बहुत बढ़िया, ऐप में अब वेरिफाइड दिखने लगा। धन्यवाद!"},
        ],
        "escalation_reasons": [],
        "hold_reasons": [
            {"reason": "crm_or_account_lookup", "turn_id": "T02"},
        ],
        "resolution_status": "resolved",
        "resolution_summary": "Manually verified PAN middle-name mismatch and approved pending KYC status",
        "sentiment_trajectory": "positive_throughout",
        "notes": "Devanagari Hindi transcript with single CRM lookup hold and zero escalation",
    },
    {
        "transcript_id": "tx_hindi_002",
        "language": "hi",
        "intent": "order_and_delivery",
        "sub_intent": "wrong_or_damaged_item",
        "turns": [
            {"speaker": "ग्राहक", "timestamp": "00:03", "text": "मुझे टूटा हुआ मिक्सर जार मिला है और यह मेरी तीसरी कॉल है, पिछली दो बार सिर्फ टिकट नंबर देकर छोड़ दिया।"},
            {"speaker": "एजेंट", "timestamp": "00:12", "text": "असुविधा के लिए खेद है, मैं कूरियर पार्टनर से पिकअप स्लॉट कन्फर्म करने के लिए कॉल होल्ड पर रख रहा हूँ।"},
            {"speaker": "एजेंट", "timestamp": "01:50", "text": "धन्यवाद। कल सुबह 10 बजे का एक्सप्रेस रिप्लेसमेंट पिकअप बुक कर दिया गया है और बार-बार कॉल करनी पड़ी इसलिए सीनियर टीम को प्रायोरिटी एस्केलेशन भी मार्क कर दिया है।"},
            {"speaker": "ग्राहक", "timestamp": "02:02", "text": "ठीक है, कल पिकअप हो जाना चाहिए।"},
        ],
        "escalation_reasons": [
            {"reason": "unresolved_repeat_contact", "turn_id": "T01"},
        ],
        "hold_reasons": [
            {"reason": "outbound_verification_check", "turn_id": "T02"},
        ],
        "resolution_status": "callback_or_followup_scheduled",
        "resolution_summary": "Booked express replacement pickup for damaged mixer jar tomorrow 10 AM and flagged repeat-contact escalation",
        "sentiment_trajectory": "neutral_throughout",
        "notes": "Devanagari Hindi outbound courier hold + repeat contact escalation",
    },
    {
        "transcript_id": "tx_spanish_001",
        "language": "es",
        "intent": "billing_and_payments",
        "sub_intent": "double_charge",
        "turns": [
            {"speaker": "Cliente", "timestamp": "00:04", "text": "Hola, revisé mi tarjeta Visa y me cobraron dos veces la suscripción mensual de 29 dólares."},
            {"speaker": "Agente", "timestamp": "00:11", "text": "Lamento mucho el inconveniente. ¿Me permite ponerlo en espera un minuto mientras verifico la pasarela bancaria y su historial de facturación?"},
            {"speaker": "Cliente", "timestamp": "00:16", "text": "Sí, claro, aquí espero."},
            {"speaker": "Agente", "timestamp": "01:35", "text": "Gracias por esperar en línea. Efectivamente hubo un cobro duplicado por reintento de red; ya procesé el reembolso de 29 USD con código ARN 884920."},
            {"speaker": "Cliente", "timestamp": "01:46", "text": "Excelente, muchas gracias por resolverlo tan rápido."},
        ],
        "escalation_reasons": [],
        "hold_reasons": [
            {"reason": "outbound_verification_check", "turn_id": "T02"},
        ],
        "resolution_status": "resolved",
        "resolution_summary": "Verified duplicate USD 29 card capture and issued refund with ARN 884920",
        "sentiment_trajectory": "frustrated_to_satisfied",
        "notes": "Spanish billing double charge with explicit hold",
    },
    {
        "transcript_id": "tx_spanish_002_hard_neg",
        "language": "es",
        "intent": "subscription_and_plan",
        "sub_intent": "promo_or_coupon_not_applied",
        "turns": [
            {"speaker": "Cliente", "timestamp": "00:03", "text": "Buenas tardes, intenté usar el cupón NAVIDAD20 al renovar mi plan pero me dio error."},
            {"speaker": "Asesora", "timestamp": "00:09", "text": "Dame un segundito aquí mismo en pantalla... listo, ya apliqué el 20% de descuento manualmente a tu factura activa."},
            {"speaker": "Cliente", "timestamp": "00:18", "text": "¡Genial! Ya veo el nuevo monto con descuento en la app. Mil gracias."},
        ],
        "escalation_reasons": [],
        "hold_reasons": [],
        "resolution_status": "resolved",
        "resolution_summary": "Manually applied 20% NAVIDAD20 promotional discount to active renewal invoice",
        "sentiment_trajectory": "positive_throughout",
        "notes": "Spanish hard negative: 'Dame un segundito' without actual hold must yield NULL",
    },
    {
        "transcript_id": "tx_english_001",
        "language": "en",
        "intent": "technical_support",
        "sub_intent": "service_outage_or_downtime",
        "turns": [
            {"speaker": "Customer", "timestamp": "00:05", "text": "Our production API webhook stream has been returning 503 errors for the past 45 minutes across all endpoints."},
            {"speaker": "Agent", "timestamp": "00:13", "text": "I see the alerts on your tenant ID. Please allow me to place you on hold while our internal telemetry tool loads—it is experiencing heavy latency right now."},
            {"speaker": "Customer", "timestamp": "00:18", "text": "Okay, please hurry, this is blocking checkout."},
            {"speaker": "Agent", "timestamp": "02:05", "text": "Thank you for holding. I confirmed a regional ingress cluster partition that requires L2 site-reliability engineering intervention. I am escalating and warm-transferring you to L2 SRE now."},
        ],
        "escalation_reasons": [
            {"reason": "technical_l2_engineering_handoff", "turn_id": "T04"},
        ],
        "hold_reasons": [
            {"reason": "backend_tool_latency_or_outage", "turn_id": "T02"},
        ],
        "resolution_status": "escalated_pending",
        "resolution_summary": "Confirmed regional ingress partition causing 503 webhook errors and warm-transferred to L2 SRE",
        "sentiment_trajectory": "remained_frustrated",
        "notes": "English B2B technical incident with backend tool latency hold + L2 handoff",
    },
    {
        "transcript_id": "tx_english_002",
        "language": "en",
        "intent": "subscription_and_plan",
        "sub_intent": "auto_renewal_cancellation",
        "turns": [
            {"speaker": "Customer", "timestamp": "00:02", "text": "Hi, please turn off auto-renewal on my annual Pro subscription before next week's billing date."},
            {"speaker": "Agent", "timestamp": "00:09", "text": "Done! I have disabled auto-renewal on your Pro plan and emailed confirmation; your access remains active through December 22."},
            {"speaker": "Customer", "timestamp": "00:15", "text": "Got the email. Appreciate the quick help!"},
        ],
        "escalation_reasons": [],
        "hold_reasons": [],
        "resolution_status": "resolved",
        "resolution_summary": "Disabled annual Pro plan auto-renewal and sent email confirmation; access active until Dec 22",
        "sentiment_trajectory": "positive_throughout",
        "notes": "Clean zero-hold zero-escalation English chat",
    },
    {
        "transcript_id": "tx_mixed_es_en_001",
        "language": "mixed",
        "intent": "account_and_kyc",
        "sub_intent": "account_locked_or_suspended",
        "turns": [
            {"speaker": "Agent", "timestamp": "00:02", "text": "Thank you for calling support, how can I help with your account today?"},
            {"speaker": "Customer", "timestamp": "00:08", "text": "Hi, my account got locked after travel... perdón, mi inglés no es muy bueno, ¿tienen algún agente que hable español para explicar el bloqueo de seguridad?"},
            {"speaker": "Agent", "timestamp": "00:16", "text": "No problem at all! Let me transfer you right now to our dedicated Spanish security desk so they can unlock your account."},
        ],
        "escalation_reasons": [
            {"reason": "language_or_skill_transfer", "turn_id": "T03"},
        ],
        "hold_reasons": [],
        "resolution_status": "escalated_pending",
        "resolution_summary": "Transferred locked travel-flagged account call from English queue to dedicated Spanish security desk",
        "sentiment_trajectory": "neutral_throughout",
        "notes": "Bilingual EN->ES switch triggering language skill transfer",
    },
]


def main() -> None:
    taxonomy = Taxonomy.from_yaml(ROOT / "configs/taxonomy.yaml")
    builder = SlotDatasetBuilder(taxonomy)

    raw_dir = ROOT / "data/raw"
    proc_dir = ROOT / "data/processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    (raw_dir / "seed_multilingual_records.json").write_text(
        json.dumps(SEED_RECORDS, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    records = [AnnotatedTranscriptRecord.from_dict(x) for x in SEED_RECORDS]
    train_records = records[:7]
    val_records = records[5:]  # Includes ES, EN, and mixed examples for validation

    train_stats = builder.export_sft_jsonl(train_records, proc_dir / "train_slots.jsonl")
    val_stats = builder.export_sft_jsonl(val_records, proc_dir / "val_slots.jsonl")
    (proc_dir / "val_records.json").write_text(
        json.dumps(SEED_RECORDS[5:], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("[Dataset Ready] Multilingual Parallel-Slot SFT Files Generated:")
    print(f"  Train JSONL : {proc_dir / 'train_slots.jsonl'} ({train_stats})")
    print(f"  Val JSONL   : {proc_dir / 'val_slots.jsonl'} ({val_stats})")


if __name__ == "__main__":
    main()
