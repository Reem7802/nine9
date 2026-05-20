"""
تسعة — Analyze Router
======================
Endpoints:
    POST /analyze        — upload audio file → full JSON analysis
    POST /analyze/text   — raw Arabic text  → full JSON analysis
"""

from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from core.classifier import analyze_text, transcribe_audio

router = APIRouter()

# =============================================================================
# SCHEMAS
# =============================================================================

class TextRequest(BaseModel):
    text: str

class AnalysisResponse(BaseModel):
    transcript:           str
    intent:               str
    intent_confidence:    float
    emotion:              str
    emotion_confidence:   float
    priority:             str
    action:               str
    action_message_ar:    str
    emotion_boosted:      bool
    complaint_form:       dict
    intent_scores:        dict
    emotion_scores:       dict

# =============================================================================
# POST /analyze  — audio file
# =============================================================================

@router.post("/", response_model=AnalysisResponse)
async def analyze_audio(file: UploadFile = File(...)):
    """
    Upload a WAV / MP3 / M4A audio file.
    Returns full intent + emotion analysis with auto-filled complaint form.
    """
    allowed = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac"}
    ext     = "." + file.filename.split(".")[-1].lower() if "." in file.filename else ""

    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {allowed}",
        )

    audio_bytes = await file.read()

    if len(audio_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty audio file")

    if len(audio_bytes) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large. Max 25MB")

    try:
        transcript = await transcribe_audio(audio_bytes, file.filename)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

    if not transcript:
        raise HTTPException(status_code=422, detail="Could not transcribe audio — no speech detected")

    try:
        result = analyze_text(transcript)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

    return result

# =============================================================================
# POST /analyze/text  — raw text (for testing without audio)
# =============================================================================

@router.post("/text", response_model=AnalysisResponse)
async def analyze_raw_text(request: TextRequest):
    """
    Send raw Arabic text directly.
    Useful for testing without audio, or when STT is handled client-side.
    """
    text = request.text.strip()

    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    if len(text) > 1000:
        raise HTTPException(status_code=400, detail="Text too long. Max 1000 characters")

    try:
        result = analyze_text(text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

    return result
