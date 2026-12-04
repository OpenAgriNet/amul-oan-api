from pydantic import BaseModel, Field
from typing import Optional, Literal
from app.personas import ChatPersona


class BaseChatRequest(BaseModel):
    """Fields common to the chat and voice request surfaces."""
    query: str = Field(..., description="The user's chat query")
    session_id: Optional[str] = Field(
        None,
        description="Session ID for conversation context and Langfuse Sessions (same ID = one session; omit for a new conversation)",
    )
    # Chat supports the full translation set (13 langs); voice narrows this to gu/en.
    source_lang: str = Field('gu', description="Source language code")
    target_lang: str = Field('gu', description="Target language code")
    user_id: str = Field('anonymous', description="User identifier (expected to be phone number for farmer context)")


class ChatRequest(BaseChatRequest):
    channel: Literal['web', 'whatsapp'] = Field('web', description="Calling channel")
    stream: Optional[bool] = Field(True, description="When True (default), return SSE stream. When False, return a single JSON response.")
    persona: Optional[ChatPersona] = Field(
        None,
        description="Test-only persona override; honored only when CHAT_PERSONA_OVERRIDE_ENABLED=true",
    )
    input_method: Optional[str] = Field(
        None,
        description="How the farmer entered the question: typed, speech_to_text, home_question, faq or "
        "suggestion. Recorded on the turn's telemetry; omit when not known.",
    )


class VoiceRequest(BaseChatRequest):
    # Raya sends gu or en. A static-token caller may send any reply language (chat's
    # gu, en, hi, mr, bn, pa, and kn) as a hint; the reply language is identified
    # from the words each turn (app/voice/reply_language.py).
    source_lang: Literal['gu', 'en', 'hi', 'mr', 'bn', 'pa', 'kn'] = Field('gu', description="Source language code (gu, en, hi, mr, bn, pa, kn)")
    provider: Optional[Literal['RAYA']] = Field(None, description="Provider for the voice service - can be RAYA or None")
    process_id: Optional[str] = Field(None, description="Process ID for tracking and hold messages")
    call_type: Literal['inbound', 'outbound'] = Field(
        'inbound',
        description="Direction of the call as reported by the provider (inbound=farmer called us, outbound=we called the farmer). Optional; defaults to inbound.",
    )


class TranscribeRequest(BaseModel):
    audio_content: str = Field(..., description="Base64 encoded audio content")
    source_lang: str = Field('gu', description="Source language code")
    service_type: Literal['bhashini', 'whisper'] = Field('bhashini', description="Transcription service to use")
    session_id: Optional[str] = Field(None, description="Session ID")


class SuggestionsRequest(BaseModel):
    session_id: str = Field(..., description="Session ID to get suggestions for")
    target_lang: str = Field('gu', description="Target language for suggestions")
    scope: Optional[Literal['agui-v1']] = Field(None, description="Use authenticated AG-UI conversation suggestions")


class TTSRequest(BaseModel):
    text: str = Field(..., description="Text to convert to speech")
    target_lang: str = Field('gu', description="Target language code for TTS")
    session_id: Optional[str] = Field(None, description="Session ID")
    service_type: Literal['bhashini', 'raya'] = Field('bhashini', description="TTS service to use")
