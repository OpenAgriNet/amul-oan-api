"""The voice surface, and the voice transport's adapter over ``run_turn``.

``stream_voice_message`` is what voice-oan-api's ``stream_voice_message``
(``app/services/voice.py`` at amul-dev ``3b19835``) did around the turn: work out
whether this is an outbound call's consent turn, wire in the call's staleness
check and the telephony nudge, and release the session once the turn is over.
The turn itself is ``run_turn`` with voice's pieces.
"""
from __future__ import annotations

import dataclasses
from contextlib import aclosing
from types import MappingProxyType
from typing import AsyncGenerator, Optional

from fastapi import BackgroundTasks, Request

from agents.tools.farmer import normalize_phone_to_mobile
from app.config import settings
from app.llm_core import runtime
from app.services import heat_alert_call
from app.services.chat import _BackgroundTasksScheduler, run_turn
from app.turn.types import (
    AgentActivityEmission,
    ArtifactEmission,
    Emission,
    SideChannelEmission,
    Surface,
    SurfaceProfile,
    TelephonyCall,
    TextEmission,
    Turn,
)
from app.utils import SessionRequestOwner, release_session_request_ownership
from app.voice import duplicates
from app.voice import reply_language
from app.voice import outbound as _outbound
from app.voice.agent_input import voice_agent_input
from app.voice.background import voice_background
from app.voice.classifiers import voice_classifiers
from app.voice.liveness import CallStaleness, RayaNudgeSender, VoiceLiveness
from app.voice.pretranslation import voice_pretranslation
from app.voice.sink import VoiceSink, _prepare_voice_output, failure_reply, render_for_caller
from app.voice.telemetry import RouteTimings, VoiceTelemetry
from helpers.utils import get_logger

logger = get_logger(__name__)

#: Voice's reply budget: a caller is in silence after the nudge. 2 of 25,823
#: voice turns (10-27 Nov 2026) took longer than 30 s in all. 30 s, not less,
#: leaves the managed tier ~10 s after the OSS tier's 20 s timeout: the 233
#: voice turns it answered (30 days to 29 Nov) finished the agent at p50 23 s,
#: p90 26 s.
VOICE_REPLY_BUDGET_SECONDS = 30.0

#: The voice surface's population of the seam.
VOICE_SURFACE = SurfaceProfile(
    surface=Surface.VOICE,
    classifiers=voice_classifiers(render_for_caller),
    sink=VoiceSink,
    telemetry=VoiceTelemetry,
    background=voice_background(render_for_caller),
    liveness=VoiceLiveness,
    pretranslation=voice_pretranslation(render_for_caller),
    agent_input=voice_agent_input(render_for_caller),
    failure_reply=failure_reply,
    reply_budget_seconds=VOICE_REPLY_BUDGET_SECONDS,
)


async def _is_outbound_consent_turn(session_id: str, call_type: str, history: list) -> bool:
    """Whether this turn is the farmer's reply to the provider's opening question.

    The stage is read from Redis (not history) so it survives trimming, and is
    read on every turn while outbound calls are on, because the provider is not
    guaranteed to re-stamp call_type after the first request.
    """
    if not runtime.surface_setting("voice", "outbound_intro_enabled", settings.outbound_intro_enabled):
        return False
    stage = await _outbound.get_stage(session_id)
    return (
        (_outbound.is_outbound(call_type) and stage is None and not history)
        # Sessions opened by the removed in-app intro that are still mid-call
        # are past the intro, so their next turn is the consent reply.
        or stage == _outbound.STAGE_INTRO_SENT
    )


async def stream_voice_message(
    *,
    query: str,
    session_id: str,
    source_lang: str,
    target_lang: str,
    user_id: str,
    history: list,
    user_info: dict,
    provider: Optional[str],
    process_id: Optional[str],
    call_type: str,
    owner: Optional[SessionRequestOwner],
    http_request: Optional[Request],
    background_tasks: BackgroundTasks,
    route: Optional[RouteTimings] = None,
    lang_marker: Optional[str] = None,
    lang_ack: Optional[str] = None,
    switch_only: bool = False,
) -> AsyncGenerator[str, None]:
    """The voice transport's adapter over ``run_turn``.

    Each emission goes out as voice sent it: through voice's output normalizer,
    except a raw one (the hang-up token, which must stay exact). The nudge goes
    out through the telephony provider, not this stream. The session is released
    however the turn ends. An answer the agent gave is kept for a moment, and a
    request with the same words in that moment is given it again
    (``app/voice/duplicates.py``).

    With ``lang_marker`` (a reply language code), the stream opens with its
    ``<lang:CODE> `` marker and the words follow in chunks that end on
    whitespace. The marker is the transport's: it is not in the turn, so not in
    history, translation, telemetry or the answer kept for a repeat.

    ``lang_ack`` is the switch acknowledgement, already in the reply language.
    With ``switch_only`` it is the turn's whole reply, answered by the language
    switch classifier (in history and telemetry like any fixed reply). Otherwise
    it is said right after the marker, before the agent starts, through the
    same output normalizer and never translated; the agent's answer follows. It
    is in the answer kept for a repeat (what the caller heard) but not in the
    agent's history, which is the agent's own English.
    """
    call_type = _outbound.normalize_call_type(call_type)
    target = (target_lang or "gu").strip().lower()
    try:
        heat_alert = await heat_alert_call.context_for_call(
            session_id, normalize_phone_to_mobile(user_id or ""), call_type
        )
        # The heat-alert call has its own opening question; the milk-readout consent gate is not it.
        consent_turn = False if heat_alert else await _is_outbound_consent_turn(session_id, call_type, history)
        if consent_turn:
            logger.info(
                "Outbound consent turn; session_id=%s process_id=%s query_chars=%s",
                session_id, process_id, len(query or ""),
            )
        repeated_answer = await duplicates.answer_to_repeat(session_id, query)
        # The outbound consent and heat-alert turns are answered by their own
        # gates: an acknowledgement goes first there, but never replaces them.
        switch_only = bool(lang_ack) and switch_only and not consent_turn and not heat_alert
        if repeated_answer is not None:
            # A repeat is said again as it was heard, acknowledgement included.
            lang_ack, switch_only = None, False
        turn = Turn(
            query=query,
            session_id=session_id,
            source_lang=source_lang,
            # As voice read it: an empty or padded value is still Gujarati,
            # not a language that turns translation off.
            target_lang=target,
            user_id=user_id,
            authenticated_user=MappingProxyType(dict(user_info or {})),
            history=tuple(history),
            history_session_id=session_id,
            persona="farmer",
            call=TelephonyCall(
                process_id=process_id,
                outbound_consent_turn=consent_turn,
                provider=provider,
                call_type=call_type,
                heat_alert=heat_alert,
                request_epoch=owner.epoch if owner is not None else None,
                trace_id=owner.trace_id if owner is not None else None,
                utterance_id=owner.utterance_id if owner is not None else None,
                repeated_answer=repeated_answer,
                language_switch_ack=lang_ack if switch_only else None,
            ),
        )
        telemetry: Optional[VoiceTelemetry] = None

        def _telemetry(*args, **kwargs) -> VoiceTelemetry:
            # Kept, to read how the turn ended.
            nonlocal telemetry
            telemetry = VoiceTelemetry(*args, route=route, **kwargs)
            return telemetry

        surface = dataclasses.replace(VOICE_SURFACE, telemetry=_telemetry)
        turn_stream = run_turn(
            turn,
            surface,
            scheduler=_BackgroundTasksScheduler(background_tasks),
            side_channel=RayaNudgeSender(session_id=session_id, process_id=process_id),
            is_stale=CallStaleness(
                http_request=http_request, owner=owner, session_id=session_id, process_id=process_id
            ),
        )
        heard: list[str] = []
        pending = ""  # with a marker: the words after the last whitespace, not yet sent
        if lang_marker:
            yield reply_language.marker(lang_marker)
        if lang_ack and not switch_only:
            (said,) = _render_voice_emission(TextEmission(lang_ack), target)
            if said.strip():
                said = said.strip() + " "
                heard.append(said)
                yield said
        # aclosing: a hang-up closes the turn now, so it records the disconnect
        # and releases the session rather than waiting for the event loop.
        async with aclosing(turn_stream) as emissions:
            async for emission in emissions:
                try:
                    chunks = _render_voice_emission(emission, target)
                except Exception as exc:
                    # Rendering failed: the turn failed, the caller did not leave.
                    await emissions.athrow(exc)
                    raise
                if lang_marker:
                    chunks, pending = _on_whitespace(chunks, pending, raw=getattr(emission, "raw", False))
                heard.extend(chunks)
                for chunk in chunks:
                    yield chunk
        if pending:
            heard.append(pending)
            yield pending
        if telemetry is not None and telemetry.outcome == "success":
            await duplicates.remember_answer(session_id, query, heard)
    finally:
        released = await release_session_request_ownership(owner)
        if owner is not None:
            logger.info(
                "Session ownership released - session_id=%s process_id=%s epoch=%s released=%s",
                session_id,
                process_id,
                owner.epoch,
                released,
            )


def _on_whitespace(chunks: tuple[str, ...], pending: str, *, raw: bool) -> tuple[tuple[str, ...], str]:
    """``chunks`` re-cut to end on whitespace: (what to send now, what is held).
    A raw chunk (the hang-up token) is sent whole, after what was held."""
    if raw:
        return tuple(c for c in (pending, *chunks) if c), ""
    text = pending + "".join(chunks)
    cut = max(text.rfind(" "), text.rfind("\n")) + 1
    return ((text[:cut],) if cut else ()), text[cut:]


def _render_voice_emission(emission: Emission, target_lang: str) -> tuple[str, ...]:
    """What one emission becomes on the voice wire: zero or one chunk."""
    if isinstance(emission, TextEmission):
        if emission.raw:
            return (emission.text,)
        return (_prepare_voice_output(emission.text, target_lang),)
    if isinstance(emission, (AgentActivityEmission, SideChannelEmission, ArtifactEmission)):
        # The nudge goes through the provider's endpoint, the commit signal is
        # llm_core's, and a private document is never spoken.
        return ()
    raise TypeError(f"voice adapter cannot render emission {emission!r}")
