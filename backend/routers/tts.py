"""
تسعة — TTS Router
==================
POST /tts  — converts Arabic text to speech using Edge TTS
            returns audio/mpeg stream
"""

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import edge_tts
import io

router = APIRouter()

# ar-SA-HamedNeural  — male, natural Saudi Arabic
VOICE = "ar-SA-HamedNeural"


class TTSRequest(BaseModel):
    text: str
    voice: str = VOICE


@router.post("/")
async def text_to_speech(request: TTSRequest):
    text  = request.text.strip()
    voice = request.voice or VOICE

    if not text:
        return {"error": "text is empty"}

    communicate  = edge_tts.Communicate(text, voice)
    audio_bytes  = io.BytesIO()

    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_bytes.write(chunk["data"])

    audio_bytes.seek(0)

    return StreamingResponse(
        audio_bytes,
        media_type="audio/mpeg",
        headers={"Cache-Control": "no-cache"},
    )