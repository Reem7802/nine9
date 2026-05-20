"""
تسعة — Conversation Router
===========================
Manages the multi-turn conversation state and flow.

POST /conversation/start   — first message from customer → returns intent + first question
POST /conversation/answer  — customer answers a question → returns next question or resolution
POST /conversation/resolve — final resolution + broadcast to agent
"""

from fastapi import APIRouter
from pydantic import BaseModel
from core.classifier import analyze_text, transcribe_audio
from core.flow_engine import (
    get_flow, apply_emotion_boost,
    get_emotion_ack, get_agent_emotion_alert,
    PRIORITY_LEVELS,
)
from .ws import manager
import json, time

router = APIRouter()


# ── Schemas ───────────────────────────────────────────────────────────────────

class TextInput(BaseModel):
    text: str
    session_id: str = ""

class AnswerInput(BaseModel):
    text:         str
    session_id:   str
    intent:       str
    emotion:      str
    priority:     str
    question_idx: int        # which question we just answered (0-based)
    answers:      list[str]  # all answers collected so far


# ── In-memory session store (for hackathon — use Redis in production) ─────────
sessions: dict[str, dict] = {}


# ── POST /conversation/start ──────────────────────────────────────────────────

@router.post("/start")
async def start_conversation(req: TextInput):
    """
    Customer's first message.
    Returns: intent, emotion, priority, first question, auto_actions taken.
    """
    analysis = analyze_text(req.text)
    intent   = analysis["intent"]
    emotion  = analysis["emotion"]
    flow     = get_flow(intent)

    if not flow:
        return {
            "intent":        intent,
            "emotion":       emotion,
            "priority":      "LOW",
            "question":      "ممكن تعطيني تفاصيل أكثر عن المشكلة؟",
            "question_idx":  0,
            "auto_actions":  [],
            "ack":           get_emotion_ack(emotion),
            "done":          False,
            "analysis":      analysis,
        }

    boosted_priority = apply_emotion_boost(flow.priority, emotion)
    ack              = get_emotion_ack(emotion)
    first_question   = flow.questions[0] if flow.questions else ""

    # Store session
    session_id = req.session_id or str(int(time.time()*1000))
    sessions[session_id] = {
        "intent":    intent,
        "emotion":   emotion,
        "priority":  boosted_priority,
        "analysis":  analysis,
        "answers":   [],
        "transcript": req.text,
    }

    return {
        "session_id":    session_id,
        "intent":        intent,
        "emotion":       emotion,
        "priority":      boosted_priority,
        "question":      first_question,
        "question_idx":  0,
        "auto_actions":  flow.auto_actions,
        "ack":           ack,
        "done":          len(flow.questions) == 0,
        "analysis":      analysis,
        "emotion_boosted": boosted_priority != flow.priority,
    }


# ── POST /conversation/answer ─────────────────────────────────────────────────

@router.post("/answer")
async def process_answer(req: AnswerInput):
    """
    Customer answered a question.
    Returns: next question OR resolution if all questions answered.
    """
    flow = get_flow(req.intent)
    if not flow:
        return {"done": True, "resolution": "شكراً، تم تسجيل شكوتك."}

    # Store answer
    answers = req.answers + [req.text]
    next_idx = req.question_idx + 1

    # Check if more questions remain
    if next_idx < len(flow.questions):
        return {
            "question":      flow.questions[next_idx],
            "question_idx":  next_idx,
            "answers":       answers,
            "done":          False,
        }

    # All questions answered — resolve
    ticket_no = f"TIS-{int(time.time())%1000000:06d}"
    session   = sessions.get(req.session_id, {})

    payload = {
        **session.get("analysis", {}),
        "transcript":          session.get("transcript", ""),
        "collected_answers":   answers,
        "questions_asked":     flow.questions,
        "auto_actions":        flow.auto_actions,
        "priority":            req.priority,
        "resolution":          flow.resolution,
        "ticket_number":       ticket_no,
        "escalate":            flow.escalate,
        "agent_note":          flow.agent_note,
        "agent_emotion_alert": get_agent_emotion_alert(req.emotion),
        "ts":                  int(time.time()*1000),
    }

    # Broadcast to agent dashboard
    await manager.broadcast({"type": "result", "data": payload})

    return {
        "done":          True,
        "resolution":    flow.resolution,
        "ticket_number": ticket_no,
        "escalate":      flow.escalate,
        "answers":       answers,
        "payload":       payload,
    }
