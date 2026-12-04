"""The voice endpoint, as voice-oan-api serves it (``app/routers/voice.py`` at
amul-dev ``3b19835``). Registered only when ``VOICE_ROUTE_ENABLED`` is on."""
import time
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status

from agents.tools.farmer import normalize_phone_to_mobile
from app.auth.jwt_auth import VOICE_STATIC_TOKEN_AUTH, get_voice_user
from app.config import settings
from app.models.requests import VoiceRequest
from app.routers.chat import ClosingStreamingResponse
from app.services.voice import stream_voice_message
from app.utils import _get_message_history, claim_session_request_ownership
from app.voice import reply_language
from app.voice.telemetry import RouteTimings
from helpers.utils import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/voice", tags=["voice"])


def _require_token_for_caller(user_info: dict, user_id: str, call_type: str | None) -> None:
    """Refuse a token that cannot vouch for the ``user_id`` caller: an anonymous
    token never does. A token whose phone is not ``user_id``'s is refused with
    VOICE_REQUIRE_CALLER_MATCH on, and only logged with it off."""
    if user_info.get("auth_type") == VOICE_STATIC_TOKEN_AUTH:
        # The static token names no caller: only the listed ones may be served.
        allowed = {normalize_phone_to_mobile(c) for c in settings.voice_static_token_callers.split(",") if c.strip()}
        if normalize_phone_to_mobile(user_id) not in allowed - {""}:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Token not accepted for this caller")
        return
    sub = str(user_info.get("sub") or "")
    if user_info.get("anonymous") is True or sub.startswith("anon-"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Token not accepted for voice")
    caller = normalize_phone_to_mobile(user_id)
    if not caller or normalize_phone_to_mobile(str(user_info.get("phone") or sub)) == caller:
        return
    if settings.voice_require_caller_match:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Token does not match the caller")
    # No phone in the log: only that this request would be refused once enforced.
    logger.warning(
        "Voice caller does not match the token (not enforced) - iss: %s, call_type: %s",
        user_info.get("iss"),
        call_type,
    )


@router.get("/")
async def voice_endpoint(
    http_request: Request,
    background_tasks: BackgroundTasks,
    request: VoiceRequest = Depends(),
    user_info: dict = Depends(get_voice_user),
):
    """
    Voice endpoint that streams responses back to the client.
    Requires Authorization: Bearer <token>, a JWT or the static voice token.
    session_id is used for message history and Langfuse Sessions: same ID groups all agent runs for one conversation.

    A static-token request gets the marker contract: the reply language is read
    from the caller's words each turn (app/voice/reply_language.py), the stream
    starts with ``<lang:CODE> `` and is plain text chunked on whitespace.
    """
    _require_token_for_caller(user_info, request.user_id, request.call_type)
    started_at = time.perf_counter()
    session_id = request.session_id or str(uuid.uuid4())
    source_lang, target_lang, lang_marker = request.source_lang, request.target_lang, None
    lang_ack, switch_only = None, False
    if user_info.get("auth_type") == VOICE_STATIC_TOKEN_AUTH:
        lang = await reply_language.resolve(session_id, request.query or "", request.source_lang)
        source_lang, target_lang, lang_marker = lang.source, lang.code, lang.code
        lang_ack, switch_only = lang.ack, lang.switch_only
        logger.info(
            "Voice reply language - session_id: %s, reply_lang: %s, source: %s, reason: %s, changed: %s, "
            "ack: %s, switch_only: %s, lid_ms: %.0f",
            session_id, lang.code, lang.source, lang.reason, lang.changed,
            lang.ack_source or "none", lang.switch_only, lang.lid_ms,
        )
    # No caller phone or words in the log: only whether there is a caller, and the query's length.
    logger.info(
        "Voice request received - session_id: %s, has_user_id: %s, source_lang: %s, target_lang: %s, "
        "provider: %s, process_id: %s, call_type: %s, query_chars: %s",
        session_id,
        bool(request.user_id) and request.user_id != "anonymous",
        request.source_lang,
        request.target_lang,
        request.provider,
        request.process_id,
        request.call_type,
        len(request.query or ""),
    )
    owner_started_at = time.perf_counter()
    owner = await claim_session_request_ownership(session_id)
    ownership_claim_ms = (time.perf_counter() - owner_started_at) * 1000.0
    logger.info(
        "Session ownership claimed - session_id=%s epoch=%s process_id=%s",
        session_id,
        owner.epoch,
        request.process_id,
    )

    history_started_at = time.perf_counter()
    history = await _get_message_history(session_id)
    history_load_ms = (time.perf_counter() - history_started_at) * 1000.0
    logger.debug(f"Retrieved message history for session {session_id} - length: {len(history)}")

    return ClosingStreamingResponse(
        stream_voice_message(
            query=request.query,
            session_id=session_id,
            source_lang=source_lang,
            target_lang=target_lang,
            user_id=request.user_id,
            history=history,
            user_info=user_info,
            provider=request.provider,
            process_id=request.process_id,
            call_type=request.call_type,
            owner=owner,
            http_request=http_request,
            background_tasks=background_tasks,
            route=RouteTimings(
                started_at=started_at,
                ownership_claim_ms=ownership_claim_ms,
                history_load_ms=history_load_ms,
                history_messages=len(history),
            ),
            lang_marker=lang_marker,
            lang_ack=lang_ack,
            switch_only=switch_only,
        ),
        media_type="text/plain; charset=utf-8" if lang_marker else "text/event-stream",
        headers={"X-Accel-Buffering": "no"} if lang_marker else None,
    )
