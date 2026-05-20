"""
تسعة — Model Loader
====================
Loads MARBERT intent + emotion models and Whisper STT once at startup.
All other modules import from here — models are never loaded twice.
"""

import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import whisper

# =============================================================================
# STATE — module-level singletons
# =============================================================================

_intent_tokenizer  = None
_intent_model      = None
_intent_id2label   = None

_emotion_tokenizer = None
_emotion_model     = None
_emotion_id2label  = None

_whisper_model     = None

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
# CONFIG — update paths if your folder structure differs
# =============================================================================

INTENT_MODEL_DIR  = "../models/intent_model"
EMOTION_MODEL_DIR = "../models/emotion_model"
WHISPER_MODEL     = "large-v3"        # or "medium" / "small" for faster inference
MAX_LEN           = 128

# =============================================================================
# LOADER
# =============================================================================

def load_models():
    global _intent_tokenizer, _intent_model, _intent_id2label
    global _emotion_tokenizer, _emotion_model, _emotion_id2label
    global _whisper_model

    print(f"  Device : {DEVICE}")

    # ── Intent model ───────────────────────────────────────────────────────────
    print("  Loading intent model...")
    _intent_tokenizer = AutoTokenizer.from_pretrained(INTENT_MODEL_DIR)
    _intent_model     = AutoModelForSequenceClassification.from_pretrained(INTENT_MODEL_DIR)
    _intent_model.to(DEVICE)
    _intent_model.eval()

    with open(f"{INTENT_MODEL_DIR}/label_map.json", encoding="utf-8") as f:
        data = json.load(f)
    _intent_id2label = {int(k): v for k, v in data["id2label"].items()}

    # ── Emotion model ──────────────────────────────────────────────────────────
    print("  Loading emotion model...")
    _emotion_tokenizer = AutoTokenizer.from_pretrained(EMOTION_MODEL_DIR)
    _emotion_model     = AutoModelForSequenceClassification.from_pretrained(EMOTION_MODEL_DIR)
    _emotion_model.to(DEVICE)
    _emotion_model.eval()

    with open(f"{EMOTION_MODEL_DIR}/label_map.json", encoding="utf-8") as f:
        data = json.load(f)
    _emotion_id2label = {int(k): v for k, v in data["id2label"].items()}

    # ── Whisper ────────────────────────────────────────────────────────────────
    print(f"  Loading Whisper ({WHISPER_MODEL})...")
    _whisper_model = whisper.load_model(WHISPER_MODEL, device="cpu")

    print("  All models loaded ✓")

# =============================================================================
# GETTERS
# =============================================================================

def get_intent_model():
    return _intent_tokenizer, _intent_model, _intent_id2label

def get_emotion_model():
    return _emotion_tokenizer, _emotion_model, _emotion_id2label

def get_whisper():
    return _whisper_model

def get_device():
    return DEVICE

def get_max_len():
    return MAX_LEN