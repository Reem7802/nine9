"""
تسعة — Classifier + Action Engine
====================================
Handles:
  - MARBERT intent prediction
  - MARBERT emotion prediction
  - Whisper STT transcription
  - Action engine: maps intent + emotion → priority + action + complaint form
"""

import torch
import tempfile
import os
from core.model_loader import (
    get_intent_model,
    get_emotion_model,
    get_whisper,
    get_device,
    get_max_len,
)

# =============================================================================
# PRIORITY + ACTION MAP
# =============================================================================

PRIORITY_MAP = {
    "fraud":                 {"level": "CRITICAL", "action": "block_card_immediately",  "priority_score": 4},
    "lost_card":             {"level": "HIGH",     "action": "block_card_immediately",  "priority_score": 3},
    "suspicious_activity":   {"level": "HIGH",     "action": "escalate_to_agent",       "priority_score": 3},
    "account_blocked":       {"level": "HIGH",     "action": "escalate_to_agent",       "priority_score": 3},
    "wrong_transfer":        {"level": "HIGH",     "action": "escalate_to_agent",       "priority_score": 3},
    "duplicate_transaction": {"level": "MEDIUM",   "action": "raise_complaint",         "priority_score": 2},
    "atm_issue":             {"level": "MEDIUM",   "action": "raise_complaint",         "priority_score": 2},
    "card_not_working":      {"level": "LOW",      "action": "raise_complaint",         "priority_score": 1},
}

EMOTION_BOOST = {
    "panic":      2,
    "angry":      1,
    "worried":    1,
    "frustrated": 0,
    "confused":   0,
    "calm":       0,
}

PRIORITY_LEVELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

# Recommended action messages in Arabic for the UI
ACTION_MESSAGES_AR = {
    "block_card_immediately": "سيتم إيقاف البطاقة فوراً وفتح بلاغ",
    "escalate_to_agent":      "جاري تحويلك لأحد المختصين",
    "raise_complaint":        "سيتم رفع شكوى وإرسال رقم المتابعة",
}

# =============================================================================
# PREDICT — single model
# =============================================================================

def _predict(text: str, tokenizer, model, id2label: dict, device, max_len: int):
    encoding = tokenizer(
        text,
        max_length=max_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    input_ids      = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs   = torch.softmax(outputs.logits, dim=1).squeeze()
        pred_id = torch.argmax(probs).item()

    label      = id2label[pred_id]
    confidence = round(probs[pred_id].item(), 4)
    all_scores = {id2label[i]: round(probs[i].item(), 4) for i in range(len(id2label))}

    return label, confidence, all_scores

# =============================================================================
# TRANSCRIBE
# =============================================================================

async def transcribe_audio(audio_bytes: bytes, filename: str) -> str:
    whisper_model = get_whisper()

    suffix = os.path.splitext(filename)[-1] or ".wav"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        result = whisper_model.transcribe(
            tmp_path,
            language="ar",
            task="transcribe",
            fp16=False,
        )
        transcript = result["text"].strip()
    finally:
        os.unlink(tmp_path)

    return transcript

# =============================================================================
# ACTION ENGINE
# =============================================================================

def get_action(intent: str, emotion: str) -> dict:
    base        = PRIORITY_MAP.get(intent, {"level": "LOW", "action": "raise_complaint", "priority_score": 1})
    boost       = EMOTION_BOOST.get(emotion, 0)
    current_idx = PRIORITY_LEVELS.index(base["level"])
    new_idx     = min(current_idx + boost, len(PRIORITY_LEVELS) - 1)
    final_level = PRIORITY_LEVELS[new_idx]

    return {
        "priority":             final_level,
        "action":               base["action"],
        "action_message_ar":    ACTION_MESSAGES_AR.get(base["action"], ""),
        "emotion_boosted":      boost > 0,
        "boost_amount":         boost,
    }

# =============================================================================
# COMPLAINT FORM AUTO-FILL
# =============================================================================

def build_complaint_form(intent: str, emotion: str, transcript: str, priority: str) -> dict:
    category_map_ar = {
        "fraud":                 "احتيال مالي",
        "lost_card":             "فقدان البطاقة",
        "duplicate_transaction": "خصم مكرر",
        "suspicious_activity":   "نشاط مشبوه",
        "account_blocked":       "حساب موقوف",
        "wrong_transfer":        "تحويل خاطئ",
        "card_not_working":      "بطاقة معطلة",
        "atm_issue":             "مشكلة صراف آلي",
    }

    urgency_map = {
        "CRITICAL": "عاجل جداً",
        "HIGH":     "عاجل",
        "MEDIUM":   "متوسط",
        "LOW":      "عادي",
    }

    return {
        "complaint_category":    category_map_ar.get(intent, "أخرى"),
        "complaint_category_en": intent,
        "customer_description":  transcript,
        "urgency_level":         urgency_map.get(priority, "عادي"),
        "emotional_state":       emotion,
        "auto_filled":           True,
    }

# =============================================================================
# FULL ANALYSIS PIPELINE
# =============================================================================

def analyze_text(text: str) -> dict:
    device  = get_device()
    max_len = get_max_len()

    intent_tok,  intent_model,  intent_id2label  = get_intent_model()
    emotion_tok, emotion_model, emotion_id2label = get_emotion_model()

    intent,  intent_conf,  intent_scores  = _predict(text, intent_tok,  intent_model,  intent_id2label,  device, max_len)
    emotion, emotion_conf, emotion_scores = _predict(text, emotion_tok, emotion_model, emotion_id2label, device, max_len)

    action    = get_action(intent, emotion)
    complaint = build_complaint_form(intent, emotion, text, action["priority"])

    return {
        "transcript":      text,
        "intent":          intent,
        "intent_confidence":  intent_conf,
        "intent_scores":   intent_scores,
        "emotion":         emotion,
        "emotion_confidence": emotion_conf,
        "emotion_scores":  emotion_scores,
        "priority":        action["priority"],
        "action":          action["action"],
        "action_message_ar": action["action_message_ar"],
        "emotion_boosted": action["emotion_boosted"],
        "complaint_form":  complaint,
    }