"""
تسعة — Flow Engine
===================
Defines per-intent conversation flows:
  - questions to ask
  - auto-actions to take
  - escalation rules
  - emotion-based priority adjustments
"""

from dataclasses import dataclass, field
from typing import List, Optional


# ── Priority levels ────────────────────────────────────────────────────────────

CRITICAL = "CRITICAL"
HIGH     = "HIGH"
MEDIUM   = "MEDIUM"
LOW      = "LOW"


# ── Flow definition ────────────────────────────────────────────────────────────

@dataclass
class IntentFlow:
    intent:           str
    priority:         str
    auto_actions:     List[str]          # actions taken immediately
    questions:        List[str]          # questions to ask the customer
    resolution:       str                # what happens at the end
    escalate:         bool               # always escalate to agent?
    agent_note:       str                # note shown to agent


FLOWS: dict[str, IntentFlow] = {

    "fraud": IntentFlow(
        intent       = "fraud",
        priority     = CRITICAL,
        auto_actions = [
            "block_card_temporarily",
            "create_fraud_report",
            "escalate_to_agent",
        ],
        questions = [
            "هل العملية تمت منك؟",
            "ما هي آخر أربع أرقام من بطاقتك؟",
            "ما هو الوقت التقريبي للعملية؟",
            "هل البطاقة لا تزال بحوزتك الآن؟",
        ],
        resolution  = "تم إيقاف البطاقة مؤقتاً وفتح بلاغ احتيال. سيتواصل معك موظف مختص فوراً.",
        escalate    = True,
        agent_note  = "⚠️ حالة احتيال مشتبه بها — البطاقة موقوفة مؤقتاً — يحتاج تحقق عاجل",
    ),

    "lost_card": IntentFlow(
        intent       = "lost_card",
        priority     = HIGH,
        auto_actions = [
            "block_card_temporarily",
            "create_lost_card_report",
        ],
        questions = [
            "هل البطاقة مفقودة أم مسروقة؟",
            "متى آخر مرة استخدمتها؟",
            "هل تريد إصدار بطاقة بديلة؟",
        ],
        resolution  = "تم إيقاف البطاقة احترازياً. سيتم إرسال بطاقة بديلة خلال 3-5 أيام عمل.",
        escalate    = False,
        agent_note  = "بلاغ فقدان بطاقة — تم الإيقاف الاحترازي — ينتظر تأكيد إصدار بديلة",
    ),

    "suspicious_activity": IntentFlow(
        intent       = "suspicious_activity",
        priority     = HIGH,
        auto_actions = [
            "flag_account",
            "escalate_to_agent",
        ],
        questions = [
            "ما نوع النشاط المشبوه الذي لاحظته؟",
            "هل وصلك رمز تحقق لم تطلبه؟",
            "هل تمت محاولة دخول على حسابك؟",
            "هل شاركت معلوماتك البنكية مع أي جهة؟",
        ],
        resolution  = "تم تأمين حسابك مؤقتاً وتحويل الحالة لموظف مختص.",
        escalate    = True,
        agent_note  = "نشاط مشبوه على الحساب — يحتاج مراجعة فورية للسجلات",
    ),

    "account_blocked": IntentFlow(
        intent       = "account_blocked",
        priority     = HIGH,
        auto_actions = [
            "send_otp_verification",
        ],
        questions = [
            "هل ظهرت رسالة خطأ محددة؟",
            "هل نسيت كلمة المرور؟",
            "هل قمت بمحاولات تسجيل دخول متعددة؟",
        ],
        resolution  = "تم إرسال رمز تحقق لهاتفك. إذا استمرت المشكلة سيتم تحويلك لموظف دعم.",
        escalate    = False,
        agent_note  = "حساب موقوف — تم إرسال OTP — ينتظر تأكيد الهوية",
    ),

    "wrong_transfer": IntentFlow(
        intent       = "wrong_transfer",
        priority     = HIGH,
        auto_actions = [
            "check_transaction_status",
            "attempt_cancel_if_pending",
            "open_dispute_if_completed",
        ],
        questions = [
            "ما هو رقم الحوالة أو مرجع العملية؟",
            "ما قيمة المبلغ الذي تم تحويله؟",
            "ما وقت التحويل بالتقريب؟",
            "هل التحويل لنفس البنك أم لبنك آخر؟",
        ],
        resolution  = "إذا كانت العملية معلقة سنحاول إلغاءها. إذا اكتملت سيتم فتح طلب اعتراض.",
        escalate    = True,
        agent_note  = "تحويل خاطئ — تحقق من حالة العملية وابدأ إجراءات الاسترداد",
    ),

    "duplicate_transaction": IntentFlow(
        intent       = "duplicate_transaction",
        priority     = MEDIUM,
        auto_actions = [
            "check_duplicate_records",
            "auto_create_complaint",
        ],
        questions = [
            "هل تم الخصم مرتين لنفس العملية؟",
            "ما وقت العملية؟",
            "هل العملية من متجر أم تحويل؟",
        ],
        resolution  = "تم التحقق من السجلات. إذا كانت إحدى العمليات معلقة ستُعالج تلقائياً خلال 24 ساعة.",
        escalate    = False,
        agent_note  = "خصم مكرر — تحقق من السجلات وأرسل للاعتراضات إذا كلا الخصمين مؤكدان",
    ),

    "atm_issue": IntentFlow(
        intent       = "atm_issue",
        priority     = MEDIUM,
        auto_actions = [
            "create_atm_report",
            "notify_atm_team",
        ],
        questions = [
            "أين موقع جهاز الصراف؟",
            "هل تم خصم المبلغ دون استلام النقد؟",
            "هل البطاقة احتجزت داخل الجهاز؟",
            "ما وقت العملية؟",
        ],
        resolution  = "تم فتح بلاغ وربطه بموقع الصراف. سيتم التواصل معك خلال 24 ساعة.",
        escalate    = False,
        agent_note  = "مشكلة صراف آلي — تم إرسال البلاغ لفريق الصيانة",
    ),

    "card_not_working": IntentFlow(
        intent       = "card_not_working",
        priority     = LOW,
        auto_actions = [
            "run_card_diagnostics",
        ],
        questions = [
            "هل المشكلة أثناء السحب أم الدفع؟",
            "هل جربت البطاقة في جهاز آخر؟",
            "هل البطاقة منتهية الصلاحية؟",
        ],
        resolution  = "تم تشخيص المشكلة. سيتم إرسال بطاقة بديلة إذا لزم الأمر.",
        escalate    = False,
        agent_note  = "بطاقة معطلة — تحقق من حالة البطاقة وقرر إصدار بديلة",
    ),
}


# ── Emotion adjustments ────────────────────────────────────────────────────────

EMOTION_RULES = {
    "panic": {
        "priority_boost": 2,
        "agent_alert":    "🚨 العميل في حالة هلع — تدخل عاجل مطلوب",
        "ack_message":    "لا تقلق، أنا معك الآن وسأساعدك فوراً.",
    },
    "angry": {
        "priority_boost": 1,
        "agent_alert":    "😠 العميل غاضب — يحتاج احتواء سريع وهادئ",
        "ack_message":    "أفهم موقفك تماماً وأعتذر عما حصل. دعني أساعدك.",
    },
    "worried": {
        "priority_boost": 1,
        "agent_alert":    "😟 العميل قلق — تأكد من طمأنته",
        "ack_message":    "لا تقلق، حسابك بأمان ونحن نعمل على حل المشكلة.",
    },
    "frustrated": {
        "priority_boost": 0,
        "agent_alert":    "😤 العميل محبط — استخدم أسلوباً هادئاً",
        "ack_message":    "أفهم أن هذا محبط، سأحل لك المشكلة بأسرع وقت.",
    },
    "confused": {
        "priority_boost": 0,
        "agent_alert":    "😕 العميل مرتبك — اشرح بوضوح وبخطوات بسيطة",
        "ack_message":    "مو مشكلة، خلنا نحل الموضوع خطوة بخطوة.",
    },
    "calm": {
        "priority_boost": 0,
        "agent_alert":    "",
        "ack_message":    "",
    },
}


PRIORITY_LEVELS = [LOW, MEDIUM, HIGH, CRITICAL]

def apply_emotion_boost(base_priority: str, emotion: str) -> str:
    boost = EMOTION_RULES.get(emotion, {}).get("priority_boost", 0)
    if boost == 0:
        return base_priority
    idx     = PRIORITY_LEVELS.index(base_priority)
    new_idx = min(idx + boost, len(PRIORITY_LEVELS) - 1)
    return PRIORITY_LEVELS[new_idx]


def get_flow(intent: str) -> Optional[IntentFlow]:
    return FLOWS.get(intent)


def get_emotion_ack(emotion: str) -> str:
    return EMOTION_RULES.get(emotion, {}).get("ack_message", "")


def get_agent_emotion_alert(emotion: str) -> str:
    return EMOTION_RULES.get(emotion, {}).get("agent_alert", "")
