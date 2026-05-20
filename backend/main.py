"""
تسعة — FastAPI Backend
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import ORJSONResponse

from routers import analyze, tts, ws, conversation
from core.model_loader import load_models

app = FastAPI(
    title="تسعة API",
    description="Saudi banking emergency voice assistant",
    version="2.0.0",
    default_response_class=ORJSONResponse,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    print("\n=== تسعة — Loading models ===")
    load_models()
    print("=== Models ready ===\n")

app.include_router(analyze.router,       prefix="/analyze",       tags=["analyze"])
app.include_router(tts.router,           prefix="/tts",           tags=["tts"])
app.include_router(ws.router,            prefix="/ws",            tags=["ws"])
app.include_router(conversation.router,  prefix="/conversation",  tags=["conversation"])

@app.get("/health")
async def health():
    return {"status": "ok", "service": "تسعة", "version": "2.0.0"}

@app.get("/labels")
async def labels():
    return {
        "intent_labels": [
            "fraud", "lost_card", "duplicate_transaction",
            "suspicious_activity", "account_blocked", "wrong_transfer",
            "card_not_working", "atm_issue",
        ],
        "emotion_labels": [
            "panic", "angry", "frustrated", "calm", "confused", "worried",
        ],
    }