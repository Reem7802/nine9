"""
تسعة — Phase 2C: Inference Test
================================
Tests both trained models on custom Arabic text after training.

Run:
    python predict.py

Make sure models/intent_model/ and models/emotion_model/ exist first.
"""

import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =============================================================================
# CONFIG
# =============================================================================

INTENT_MODEL_DIR  = "models/intent_model"
EMOTION_MODEL_DIR = "models/emotion_model"
MAX_LEN           = 128
DEVICE            = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Priority rules: which intents + emotions trigger which action
PRIORITY_MAP = {
    "fraud":                  {"level": "CRITICAL", "action": "block_card_immediately"},
    "lost_card":              {"level": "HIGH",     "action": "block_card_immediately"},
    "suspicious_activity":    {"level": "HIGH",     "action": "escalate_to_agent"},
    "account_blocked":        {"level": "HIGH",     "action": "escalate_to_agent"},
    "wrong_transfer":         {"level": "HIGH",     "action": "escalate_to_agent"},
    "duplicate_transaction":  {"level": "MEDIUM",   "action": "raise_complaint"},
    "atm_issue":              {"level": "MEDIUM",   "action": "raise_complaint"},
    "card_not_working":       {"level": "LOW",      "action": "raise_complaint"},
}

EMOTION_ESCALATION = {
    "panic":      2,
    "angry":      1,
    "worried":    1,
    "frustrated": 0,
    "confused":   0,
    "calm":       0,
}

# =============================================================================
# LOAD MODEL
# =============================================================================

def load_model(model_dir):
    tokenizer  = AutoTokenizer.from_pretrained(model_dir)
    model      = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(DEVICE)
    model.eval()

    with open(f"{model_dir}/label_map.json", encoding="utf-8") as f:
        label_map = json.load(f)

    id2label = {int(k): v for k, v in label_map["id2label"].items()}
    return tokenizer, model, id2label

# =============================================================================
# PREDICT
# =============================================================================

def predict(text, tokenizer, model, id2label):
    encoding = tokenizer(
        text,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    input_ids      = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits  = outputs.logits
        probs   = torch.softmax(logits, dim=1).squeeze()
        pred_id = torch.argmax(probs).item()

    label      = id2label[pred_id]
    confidence = probs[pred_id].item()
    return label, confidence, {id2label[i]: round(probs[i].item(), 3) for i in range(len(id2label))}

# =============================================================================
# ACTION ENGINE
# =============================================================================

def get_action(intent, emotion):
    base     = PRIORITY_MAP.get(intent, {"level": "LOW", "action": "raise_complaint"})
    escalate = EMOTION_ESCALATION.get(emotion, 0)

    levels = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    current_idx = levels.index(base["level"])
    new_idx     = min(current_idx + escalate, len(levels) - 1)

    return {
        "priority": levels[new_idx],
        "action":   base["action"],
        "boosted":  escalate > 0,
    }

# =============================================================================
# FULL PIPELINE
# =============================================================================

def analyze(text, intent_tok, intent_model, intent_id2label,
                  emotion_tok, emotion_model, emotion_id2label):

    intent,  intent_conf,  intent_probs  = predict(text, intent_tok,  intent_model,  intent_id2label)
    emotion, emotion_conf, emotion_probs = predict(text, emotion_tok, emotion_model, emotion_id2label)
    action = get_action(intent, emotion)

    return {
        "text":           text,
        "intent":         intent,
        "intent_conf":    round(intent_conf, 3),
        "emotion":        emotion,
        "emotion_conf":   round(emotion_conf, 3),
        "priority":       action["priority"],
        "action":         action["action"],
        "priority_boosted_by_emotion": action["boosted"],
    }

# =============================================================================
# MAIN — test cases
# =============================================================================

TEST_CASES = [
    "تكفون الحقوني حسابي ينسرق الحين",
    "بطاقتي ضاعت وأنا برا البيت",
    "انخصم علي مرتين على نفس العملية",
    "جاني رمز تحقق وأنا ما طلبت شي",
    "حولت على آيبان غلط ابغى أوقف التحويل",
    "الصراف أكل بطاقتي وما رجعها",
    "ابي أستفسر عن خصم بحسابي",
    "وش هالإهمال عندكم كل مرة نفس المشكلة",
]

def main():
    print("\n=== تسعة — Inference Test ===\n")
    print(f"  Device: {DEVICE}\n")

    print("  Loading intent model...")
    intent_tok, intent_model, intent_id2label = load_model(INTENT_MODEL_DIR)

    print("  Loading emotion model...")
    emotion_tok, emotion_model, emotion_id2label = load_model(EMOTION_MODEL_DIR)

    print("\n" + "─" * 70)

    for text in TEST_CASES:
        result = analyze(
            text,
            intent_tok,  intent_model,  intent_id2label,
            emotion_tok, emotion_model, emotion_id2label,
        )

        boosted = " ← emotion escalated" if result["priority_boosted_by_emotion"] else ""

        print(f"\n  Text    : {result['text']}")
        print(f"  Intent  : {result['intent']:<25} (conf: {result['intent_conf']:.3f})")
        print(f"  Emotion : {result['emotion']:<25} (conf: {result['emotion_conf']:.3f})")
        print(f"  Priority: {result['priority']:<10} Action: {result['action']}{boosted}")
        print("  " + "─" * 66)

    print("\nDone ✓")


if __name__ == "__main__":
    main()
