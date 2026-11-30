import asyncio
from contextlib import ExitStack, aclosing, contextmanager, nullcontext
import anyio
from contextvars import ContextVar
from types import MappingProxyType
from typing import Any, AsyncGenerator, Mapping, Optional
from functools import lru_cache
import regex
import re
import time
from fastapi import BackgroundTasks
from agents.agrinet import agrinet_agent
from agents.doctor import DOCTOR_MAX_OUTPUT_TOKENS, doctor_agent
from agents.moderation import doctor_moderation_agent, moderation_agent
from app import llm_core, log_context, metrics
from app.llm_core import Step as _LlmStep
from app.llm_core import runtime
from app.llm_core import outage as _outage
from app.turn import external_writes
from helpers.utils import get_logger
from app.utils import (
    history_ttl,
    update_message_history,
    trim_history,
    format_message_pairs,
    set_cache,
)
from app.tasks.suggestions import create_suggestions
from app.config import settings
from app.core.cache import cache
from agents.deps import FarmerContext
from agents.farmer_context import FarmerContextBundle, get_farmer_context_bundle_by_mobile
from agents.tools.farmer import normalize_phone_to_mobile
from agents.tools import contacts as _contacts
from agents.tools.session_shc import get_session_shc_context
from app.services.memory import fetch_memory_context, memory_open_for
from app.services.translation import (
    translate_text,
    pretranslate_with_tier,
    translate_text_stream_fast,
    INDIAN_LANGUAGES,
    LANG_CODES,
)
from pydantic_ai.messages import ModelRequest, ModelResponse, UserPromptPart, TextPart
from app.services.identity_profile import (
    build_doctor_identity_response,
    build_identity_profile_table,
    is_identity_query,
)
from app.personas import ChatPersona
from app.chat_artifacts import encode_chat_artifacts
from app.services.telemetry_stamps import TURN_ROOT, turn_v1_fields, turn_v1_metadata
from app.channels.base import ChannelProfile
from app.turn.types import (
    AgentActivityEmission,
    AgentInput,
    ArtifactEmission,
    ClassifierResult,
    DeferredScheduler,
    Emission,
    Pretranslated,
    SideChannelEmission,
    SideChannelSender,
    StalenessCheck,
    Surface,
    SurfaceProfile,
    TextEmission,
    Turn,
    TurnBackground,
)


class SentenceSegmenter:
    latin_terminals = '!?.'
    jap_zh_terminals = '。！？'
    terminals = latin_terminals + jap_zh_terminals

    def __init__(self):
        # Keep horizontal separators with the sentence, but leave newlines for
        # the next batch's layout handling. Do not split line-start "1." markers.
        # A domain dot at the end of a streamed chunk waits for more text.
        self._boundary = regex.compile(r'(?<!(?:^|\n)[ \t]*\d+)[.!?。！？](?:\p{Z}+|(?=\n))')

    @lru_cache(maxsize=2**16)
    def __call__(self, line: str):
        parts = []
        start = 0
        for boundary in self._boundary.finditer(line):
            parts.append(line[start:boundary.end()])
            start = boundary.end()
        if start < len(line):
            parts.append(line[start:])
        return parts


sentence_segmenter = SentenceSegmenter()


def extract_complete_sentences(text: str):
    if not text:
        return [], ""
    sentences = sentence_segmenter(text)
    if len(sentences) <= 1:
        return [], text
    complete = sentences[:-1]
    incomplete = sentences[-1]
    return complete, incomplete


def _batch_starts_new_line_or_list(text: str) -> bool:
    """True if text starts with a newline or list marker (bullet/numbered), so we should preserve a line break before it when streaming."""
    if not text or not text.strip():
        return False
    stripped = text.lstrip()
    if text != stripped:
        return True  # leading whitespace (e.g. newline) — lost when we split into sentence batches
    if stripped.startswith(("-", "•")) and (len(stripped) == 1 or stripped[1:2].isspace() or stripped[1:2] == "."):
        return True
    if stripped.startswith("*") and (len(stripped) == 1 or stripped[1:2].isspace() or stripped[1:2] == "."):
        return True
    if re.match(r"^\d+\.\s", stripped):
        return True
    return False


def should_translate_batch(batch_text: str, word_count: int) -> bool:
    # Tuned for low-latency streaming while keeping reasonable batch size
    MIN_WORDS = 15
    MAX_WORDS = 80

    if word_count < MIN_WORDS:
        # For very short answers, still allow early flush when a sentence ends
        text_end = batch_text.rstrip()
        if text_end.endswith(('.', '!', '?')) and word_count >= 5:
            return True
        return False
    if word_count >= MAX_WORDS:
        return True

    text_end = batch_text.rstrip()

    # Paragraph break
    if text_end.endswith('\n\n'):
        return True

    # Bullet/list endings
    if text_end.endswith('\n') and len(batch_text.split('\n')) > 1:
        lines = batch_text.rstrip('\n').split('\n')
        last_line = lines[-1].strip()
        if last_line.startswith(('-', '*', '•')):
            return True
        if re.match(r'^\d+\.', last_line):
            return True

    # Sentence end
    if text_end.endswith(('.', '!', '?')):
        return True

    return False


_DOCTOR_PROVENANCE_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*{0,2})?"
    r"(?:sources?|references?|citations?|cited\s+sources?|document\s+sources?|"
    r"source\s+documents?|સ્ત્રોત|સ્રોત|સંદર્ભ)"
    r"(?:\*{0,2})?\s*[:：-]",
    re.IGNORECASE,
)
_DOCTOR_INLINE_PROVENANCE_RE = re.compile(
    r"\s*\((?:sources?|references?|citations?|સ્ત્રોત|સ્રોત|સંદર્ભ)\s*:[^)]*\)",
    re.IGNORECASE,
)
# Gemma sometimes writes a tool call as text ahead of the answer:
# `<|tool_call>call:search_documents{query:<|"|>…<|"|>,top_k:4}**Treatment…`.
_DOCTOR_TOOL_CALL_LEAK_RE = re.compile(r"<\|tool_call>.*?\}(?:<tool_call\|>)?")


def _clean_doctor_line(line: str) -> str:
    return _DOCTOR_INLINE_PROVENANCE_RE.sub("", _DOCTOR_TOOL_CALL_LEAK_RE.sub("", line))


def sanitize_doctor_answer(text: str) -> str:
    """Remove source-document audit text from a Doctor-facing answer.

    Prompt compliance is probabilistic, so the user-facing contract is enforced
    here as well. Clinical content is preserved; only explicitly labelled
    provenance lines and inline parenthetical source tags are removed.
    """
    if not text:
        return text
    kept: list[str] = []
    for line in text.splitlines(keepends=True):
        if _DOCTOR_PROVENANCE_LINE_RE.match(line):
            continue
        kept.append(_clean_doctor_line(line))
    return "".join(kept).strip()


async def _sanitize_doctor_stream(source):
    """Line-buffer a stream so provenance labels split across chunks are caught."""
    buffer = ""
    async for chunk in source:
        buffer += chunk
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            if not _DOCTOR_PROVENANCE_LINE_RE.match(line):
                yield _clean_doctor_line(line) + "\n"
    if buffer and not _DOCTOR_PROVENANCE_LINE_RE.match(buffer):
        yield _clean_doctor_line(buffer)



logger = get_logger(__name__)
SUGGESTIONS_PENDING_TTL = 30
# What the farmer is told when a turn cannot be answered: moderation failed, the
# agent's tiers all failed, or the reply budget ran out. Gujarati is voice's
# trouble line (app/voice/sink.py) with "try again" for "call again".
GENERIC_UNAVAILABLE_MESSAGE_EN = (
    "Sorry, I'm having some trouble answering your question right now. Please try again in a little while."
)
GENERIC_UNAVAILABLE_MESSAGE_GU = (
    "માફ કરશો, હાલમાં તમારા સવાલનો જવાબ આપવામાં તકલીફ થઈ રહી છે. કૃપા કરીને થોડા સમય પછી ફરી પ્રયાસ કરો."
)
GENERIC_UNAVAILABLE_MESSAGE_BN = (
    "এই মুহূর্তে আমি আপনার অনুরোধটি প্রক্রিয়া করতে পারছি না। অনুগ্রহ করে কিছুক্ষণ পরে আবার চেষ্টা করুন।"
)
GENERIC_UNAVAILABLE_MESSAGE_HI = (
    "माफ़ कीजिए, अभी आपके सवाल का जवाब देने में दिक्कत हो रही है। कृपया थोड़ी देर बाद फिर से कोशिश करें।"
)
GENERIC_UNAVAILABLE_MESSAGE_PA = (
    "ਇਸ ਸਮੇਂ ਮੈਂ ਤੁਹਾਡੀ ਬੇਨਤੀ ਤੇ ਕਾਰਵਾਈ ਨਹੀਂ ਕਰ ਸਕਦੀ। ਕਿਰਪਾ ਕਰਕੇ ਥੋੜ੍ਹੇ ਸਮੇਂ ਬਾਅਦ ਦੁਬਾਰਾ ਕੋਸ਼ਿਸ਼ ਕਰੋ।"
)
GENERIC_UNAVAILABLE_MESSAGE_MR = (
    "सध्या मी तुमची विनंती पूर्ण करू शकत नाही. कृपया थोड्या वेळाने पुन्हा प्रयत्न करा."
)
# By language code and name: the fallback when translating a system message
# fails, and the failure reply (``_failure_reply``).
_UNAVAILABLE_MESSAGE_BY_LANG = {
    "gu": GENERIC_UNAVAILABLE_MESSAGE_GU,
    "gujarati": GENERIC_UNAVAILABLE_MESSAGE_GU,
    "hi": GENERIC_UNAVAILABLE_MESSAGE_HI,
    "hindi": GENERIC_UNAVAILABLE_MESSAGE_HI,
    "bn": GENERIC_UNAVAILABLE_MESSAGE_BN,
    "bengali": GENERIC_UNAVAILABLE_MESSAGE_BN,
    "pa": GENERIC_UNAVAILABLE_MESSAGE_PA,
    "punjabi": GENERIC_UNAVAILABLE_MESSAGE_PA,
    "mr": GENERIC_UNAVAILABLE_MESSAGE_MR,
    "marathi": GENERIC_UNAVAILABLE_MESSAGE_MR,
}

# Per-language kill switches: settings flag -> the language codes it governs.
# Gujarati is always on. A disabled language drops out of both pretranslation
# (src->en) and output translation (en->target), so its requests are served in
# English like an unsupported language. Adding a language is one entry here.
_LANGUAGE_KILL_SWITCHES: dict[str, tuple[str, ...]] = {
    "hindi_chat_enabled": ("hi", "hindi"),
    "bengali_chat_enabled": ("bn", "bengali"),
    "punjabi_chat_enabled": ("pa", "punjabi"),
    "marathi_chat_enabled": ("mr", "marathi"),
}
_ALWAYS_ON_PRETRANSLATION_LANGS = frozenset({"gu", "gujarati"})

try:
    from langfuse import propagate_attributes, get_client as get_langfuse_client
except ImportError:
    propagate_attributes = None
    get_langfuse_client = None

from app.observability import root_trace_id, surface_environment

# Per-turn resolved-pipeline-config tracer (tracing-only; no behaviour change).
from app.llm_core import trace as _pipeline_trace
from app.channels.chat import profile_for as _profile_for




def _record_turn_outcome(outcome: str, session_id_safe: str) -> None:
    """Emit how the turn ended, on every exit path.

    Deliberately synchronous and never-raising: it runs in a ``finally`` that can
    execute during GeneratorExit, where awaiting is not safe.
    """
    if not get_langfuse_client:
        return
    try:
        get_langfuse_client().score_current_trace(
            name="turn_outcome",
            value=outcome,
            data_type="CATEGORICAL",
            comment="How the turn ended: success | cancelled | error",
        )
    except Exception as e:
        logger.debug("Langfuse: turn_outcome score failed: %s", e)


def _record_trace_output(output: str, label: str) -> None:
    """Best-effort: set the current trace's output. Telemetry never breaks a turn."""
    if not get_langfuse_client:
        return
    try:
        get_langfuse_client().set_current_trace_io(output=output)
    except Exception as e:
        logger.warning("Langfuse: failed to record %s output: %s", label, e)


def _disabled_chat_langs() -> set[str]:
    """Language codes whose kill switch is off. Read per turn so flags apply live."""
    disabled: set[str] = set()
    for flag, codes in _LANGUAGE_KILL_SWITCHES.items():
        if not getattr(settings, flag, True):
            disabled.update(codes)
    return disabled


def _pretranslation_source_langs(disabled_langs: set[str]) -> set[str]:
    enabled = {code for codes in _LANGUAGE_KILL_SWITCHES.values() for code in codes}
    return set(_ALWAYS_ON_PRETRANSLATION_LANGS) | (enabled - disabled_langs)


async def _localize_system_text(
    text_en: str,
    *,
    target_lang: str,
    disabled_langs: set[str],
    execution,
    max_output_chars: int | None,
    request_id: str,
) -> str:
    """Localize a short system-generated message to the target language.

    Falls back to a canned "unavailable" message in the target language when
    translation fails, or to the English text if there is none.
    """
    if not text_en or not target_lang:
        return text_en
    lang = target_lang.lower()
    if lang in {"english", "en"} or lang in disabled_langs or lang not in INDIAN_LANGUAGES:
        return text_en
    try:
        return await translate_text(
            text=text_en,
            source_lang="english",
            target_lang=target_lang,
            max_output_chars=max_output_chars,
            execution=execution,
        )
    except Exception as e:
        logger.warning(
            "request_id=%s system text translation failed target_lang=%s error=%s",
            request_id,
            target_lang,
            e,
        )
        return _UNAVAILABLE_MESSAGE_BY_LANG.get(lang, text_en)


async def _pretranslate_query(
    query: str,
    *,
    source_lang: str,
    target_lang: str,
    disabled_langs: set[str],
    execution,
    request_id: str,
) -> tuple[str, str]:
    """Translate the farmer's query to English when the source language allows it.

    Returns ``(processing_query, processing_lang)``. On failure the original
    query is kept and the agent is asked to answer in ``target_lang``.
    """
    processing_lang = "en" if target_lang.lower() in disabled_langs else target_lang
    if source_lang.lower() not in _pretranslation_source_langs(disabled_langs):
        return query, processing_lang

    pretrans_info = execution.info(_LlmStep.PRE_TRANSLATION)
    logger.debug(
        "request_id=%s variant=%s pretranslating %s->en with %s/%s",
        request_id,
        execution.profile_name,
        source_lang,
        pretrans_info.provider,
        pretrans_info.model_name,
    )
    try:
        translated = await execution.run_adapter(
            _LlmStep.PRE_TRANSLATION,
            lambda tier: pretranslate_with_tier(tier, text=query, source_lang=source_lang),
        )
    except Exception as e:
        # The query goes on untranslated: degraded, not failed.
        logger.warning(
            "pretranslation failed source_lang=%s error=%s",
            source_lang,
            type(e).__name__,
            extra={"event": "pretranslation_failed", "step": "pre_translation", "error_type": type(e).__name__},
        )
        return query, target_lang
    logger.debug(
        "pretranslation_success=True source_chars=%s translated_chars=%s", len(query), len(translated)
    )
    return translated, "en"


async def _chat_pretranslation(turn: Turn, *, execution, background) -> Pretranslated:
    """Chat's pretranslation, for ``SurfaceProfile.pretranslation``. It has no
    answer of its own to give, so the background set is not needed."""
    processing_query, processing_lang = await _pretranslate_query(
        turn.query,
        source_lang=turn.source_lang,
        target_lang=turn.target_lang,
        disabled_langs=_disabled_chat_langs(),
        execution=execution,
        request_id=turn.session_id,
    )
    return Pretranslated(query=processing_query, lang=processing_lang)


async def _load_farmer_context(
    persona: ChatPersona, user_info: Mapping[str, Any], request_id: str
) -> tuple[FarmerContextBundle, str]:
    """Cache-first farmer context for the phone in the JWT, plus its profile status.

    The status (found / anonymous / not_found / unavailable) gates farmer-only
    tools and tells the agent what it cannot do; see FarmerContext.
    """
    if persona != "farmer" or not user_info or not user_info.get("phone"):
        return FarmerContextBundle(markdown=""), "anonymous"
    try:
        bundle = await get_farmer_context_bundle_by_mobile(user_info["phone"])
    except Exception as e:
        logger.warning(
            "farmer context fetch failed: %s", e,
            extra={"event": "farmer_context_fetch_failed", "step": "farmer_context", "error_type": type(e).__name__},
        )
        logger.debug("request_id=%s farmer_profile_status=unavailable", request_id)
        return FarmerContextBundle(markdown=""), "unavailable"
    status = "found" if bundle.found else "not_found"
    logger.debug(f"request_id={request_id} farmer_context_length={len(bundle.markdown)}")
    logger.debug("request_id=%s farmer_unions=%s", request_id, bundle.unions)
    logger.debug("request_id=%s farmer_district=%s", request_id, bundle.location.get("district"))
    logger.debug("request_id=%s farmer_profile_status=%s", request_id, status)
    return bundle, status


async def _chat_prefetch(turn: Turn) -> tuple[FarmerContextBundle, str]:
    """Chat's prefetch, for ``SurfaceProfile.prefetch``: the farmer context.

    ``run_turn`` starts it right after the classifiers, so its Beckn reads run
    alongside pretranslation and moderation instead of ahead of them. Identity
    still comes only from the verified JWT (``turn.authenticated_user``).
    """
    return await _load_farmer_context(turn.persona, turn.authenticated_user, turn.session_id)


def _build_deps(
    *,
    query: str,
    session_id: str,
    lang_code: str,
    persona: ChatPersona,
    channel: ChannelProfile,
    user_info: Mapping[str, Any],
    farmer_context: tuple[FarmerContextBundle, str],
) -> FarmerContext:
    """The ONE FarmerContext of a turn, handed to pydantic-ai as ``deps``.

    This is the only way trusted identity reaches the agent: the caller's phone
    comes from the verified JWT, tools read it from ``ctx.deps`` and validate
    model-authored arguments against it, so the model never chooses whose data
    a tool touches.
    """
    bundle, farmer_profile_status = farmer_context
    # Normalized caller phone — the micro-loan tool reads this from deps so it
    # never has to trust an LLM-supplied number. None for anonymous sessions.
    mobile = (
        normalize_phone_to_mobile(user_info["phone"])
        if persona == "farmer" and user_info and user_info.get("phone")
        else None
    )
    return FarmerContext(
        query=query,
        session_id=session_id,
        lang_code=lang_code,
        farmer_info=bundle.markdown,
        farmer_unions=bundle.unions,
        farmer_profile_status=farmer_profile_status,
        farmer_district=bundle.location.get("district") or None,
        farmer_village=bundle.location.get("village") or None,
        farmer_state=bundle.location.get("state") or None,
        response_max_chars=channel.response_max_chars,
        supports_rich_artifacts=channel.supports_rich_artifacts,
        mobile=mobile,
        memory_read_allowed=memory_open_for(mobile) and user_info.get("auth_type") != "api_key",
        persona=persona,
    )


async def _write_short_circuit_history(history, decision, key: str, request_id: str, ttl_kw: dict, writer=None) -> None:
    """Persist what a classifier or the gate answered, when it asks for that."""
    if decision.history_pair is None:
        return
    messages = [*history, *decision.history_pair]
    logger.debug(
        "request_id=%s updating_history_%s_path=True total_messages=%s",
        request_id,
        decision.label,
        len(messages),
    )
    await (writer or update_message_history)(key, messages, **ttl_kw)


def _heard(answer: ClassifierResult) -> str:
    """What the caller hears for an answer given instead of the agent's."""
    return answer.canned_text + (answer.raw_tail or "")


async def _stale_outcome(is_stale: Optional[StalenessCheck], reason: str) -> Optional[str]:
    """The outcome to stop with if this request should no longer speak, else None."""
    if is_stale is None:
        return None
    return await is_stale(reason)


class ReplyBudgetExceeded(Exception):
    """The turn's reply budget ran out before the caller got any text."""


class _AnswerFailed(Exception):
    """The answer stream raised before or while the caller got it; the cause is
    what it raised (the agent's last tier, when its tiers all failed)."""


def _reply_deadline(surface: SurfaceProfile, started_at: float, execution) -> Optional[float]:
    """When the caller's first text is due (``time.monotonic()``), or None.

    None without fallback: the agent's stream then runs in this task with
    pydantic-ai's task group open across yields, and a cancel scope around one
    ``anext`` cannot exit cleanly. With fallback the stream is driven by
    ``_attempt_events``' drain task, which is safe to stop from here."""
    if not execution.config.fallback_enabled:
        return None
    budget = runtime.surface_setting(
        surface.surface.value, "reply_budget_seconds", surface.reply_budget_seconds
    )
    return started_at + budget if budget else None


async def _by_deadline(awaitable, deadline: Optional[float], writes: external_writes.TurnWrites):
    """``await awaitable``, given up at ``deadline`` with ReplyBudgetExceeded.

    The wait is cancelled in this task, as a hang-up cancels the turn, so the
    agent's stream is closed the way a disconnect closes it. No deadline once
    a tool that writes or acts outside has started (a booking): starting one
    lifts a wait already open, so the caller is never told to try again after
    a write may have happened.
    """
    if deadline is None or writes.started:
        return await awaitable
    with anyio.move_on_after(deadline - time.monotonic()) as scope:
        writes.hold(scope)
        try:
            return await awaitable
        finally:
            writes.release(scope)
    raise ReplyBudgetExceeded("no reply within the turn's budget")


async def _reap_prefetch(task: asyncio.Future) -> None:
    """Cancel a prefetch the turn ended without needing, and let it unwind.

    A no-op when the agent input already awaited it. Never raises: a result or
    failure nobody read is dropped here, so asyncio does not warn about it.
    """
    if not task.done():
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)


_NO_CHUNK = object()

# The species the farmer named, for the translator (translation.species_context_rule).
# Read from the English query the agent gets. Cattle and other animals' words are
# listed so naming one ends an earlier camel conversation; "goat milk" as a product
# does not name the animal.
_NAMED_SPECIES = {
    "camel": re.compile(r"\bcamels?\b", re.I),
    "goat": re.compile(r"\bgoats?\b", re.I),
    "sheep": re.compile(r"\bsheep\b|\blambs?\b|\bewes?\b", re.I),
    "cattle": re.compile(r"\bcows?\b|\bcattle\b|\bbuffalo(?:e?s)?\b|\bheifers?\b|\bbull(?:ock)?s?\b|\box(?:en)?\b", re.I),
    "other": re.compile(r"\bhorses?\b|\bfoals?\b|\bmares?\b|\bpoultry\b|\bhens?\b|\bchickens?\b", re.I),
}
_SPECIES_MILK = re.compile(r"\b(?:camel|goat|sheep)\s+milk\b", re.I)


def named_species(english_query: str, history) -> str | None:
    """camel, goat or sheep when the farmer's latest message that names an animal
    names that one alone; None when it names cattle, another animal, several, or
    none (a goat question that mentions a cow gets None: the safe side). Reads this
    message, then the farmer's messages in ``history`` (the agent's, trimmed),
    newest first."""
    texts = [english_query] + [
        part.content
        for message in reversed(history)
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]
    for text in texts:
        text = _SPECIES_MILK.sub("", text)
        found = {name for name, pattern in _NAMED_SPECIES.items() if pattern.search(text)}
        if found:
            name = found.pop()
            return name if not found and name not in ("cattle", "other") else None
    return None


async def _gate_first_chunk(english_src, background):
    """Pull the agent's first chunk, then ask the gate before anything is emitted.

    The background checks keep running while the agent starts, so their latency
    stays off the turn unless one of them says no. Returns the gate's answer
    and ``None`` when it says no (the agent's stream is closed), else ``None``
    and a stream that replays the first chunk. A failure before the first chunk
    comes out of that stream, as it does without a gate: a turn the checks
    refuse is refused, and the sink sees the failure like any later one.
    """
    first = _NO_CHUNK
    error = None
    try:
        try:
            first = await english_src.__anext__()
        except StopAsyncIteration:
            pass
        except Exception as exc:
            error = exc
        decision = await background.gate()
    except BaseException:
        # A hang-up while the gate waits, or a gate that fails: the agent's
        # stream must not be left open behind the turn.
        await english_src.aclose()
        raise
    if decision is not None:
        await english_src.aclose()
        return decision, None

    async def _replayed():
        async with aclosing(english_src):
            if error is not None:
                raise error
            if first is not _NO_CHUNK:
                yield first
            async for chunk in english_src:
                yield chunk

    return None, _replayed()


async def _stream_to_client(
    english_src,
    *,
    translate_to: str | None,
    max_output_chars: int | None,
    execution,
    output_chunks: list[str],
    root=None,
    species: str | None = None,
):
    """Pass the English stream through, or sentence-batch and stream-translate it.

    Everything yielded is also appended to ``output_chunks`` for the trace.
    A batch whose translation fails is sent in English rather than dropped.
    ``root`` is the turn's root span: the translation is turn.v1's post_translation
    step, one span under it with each call's generation under that.
    """
    if not translate_to:
        async for chunk in english_src:
            output_chunks.append(chunk)
            yield chunk
        return

    step = _PostTranslation(root, execution)

    async def translate(text: str, label: str):
        # Sentence batching drops the line break before a list item; restore it.
        if output_chunks and _batch_starts_new_line_or_list(text):
            output_chunks.append("\n")
            yield "\n"
        delivered: list[str] = []
        try:
            async for translated_chunk in translate_text_stream_fast(
                text=text,
                source_lang="english",
                target_lang=translate_to,
                max_output_chars=max_output_chars,
                execution=execution,
                parent=step.open(),
                species=species,
            ):
                output_chunks.append(translated_chunk)
                delivered.append(translated_chunk)
                yield translated_chunk
        except Exception as e:
            logger.warning(
                "%s translation failed, falling back to English: %s", label, type(e).__name__,
                extra={"event": "translation_failed_english_fallback", "step": "post_translation",
                       "error_type": type(e).__name__},
            )
            step.failed(e)
            output_chunks.append(text)
            delivered.append(text)
            yield text
        finally:
            step.record(text, delivered)

    try:
        sentence_buffer = ""
        batch: list[str] = []
        batch_word_count = 0
        async for chunk in english_src:
            complete_sentences, sentence_buffer = extract_complete_sentences(sentence_buffer + chunk)
            if not complete_sentences:
                continue
            batch.extend(complete_sentences)
            batch_word_count += sum(len(s.split()) for s in complete_sentences)
            batch_text = "".join(batch)
            if should_translate_batch(batch_text, batch_word_count):
                async for out in translate(batch_text, "Optimised batch"):
                    yield out
                batch, batch_word_count = [], 0
        if batch:
            async for out in translate("".join(batch), "Final batch"):
                yield out
        if sentence_buffer.strip():
            async for out in translate(sentence_buffer, "Tail fragment"):
                yield out
    finally:
        step.close()


class _PostTranslation:
    """turn.v1's post_translation step of a chat turn: one span, a direct child of the
    root, opened at the first batch the sink translates and closed when the answer is
    out. The English given to translation in, what translation delivered out (a batch
    whose translation failed went out in English), the step's tiers as the pipeline
    trace recorded them, and level ERROR with the reason when a batch's translation
    failed. Each call's stream_translation generation nests under it, so pydantic-ai's
    spans, opened under the current span (the agent's), do not.

    A turn without a root (tracing off, a sink run on its own) opens no span, and the
    calls open their generations under the current span as before.
    """

    def __init__(self, root, execution) -> None:
        self._root = root
        self._execution = execution
        self._span = None
        self._given: list[str] = []
        self._delivered: list[str] = []
        self._failure: str | None = None

    def open(self):
        """The span, opened at the first batch; None without a root."""
        if self._span is None and self._root is not None:
            try:
                self._span = self._root.start_observation(name="post_translation", as_type="span")
            except Exception as e:  # pragma: no cover - tracing must never break the turn
                logger.debug("post_translation span unavailable: %s", e)
                self._root = None
        return self._span

    def record(self, given: str, delivered: list[str]) -> None:
        self._given.append(given)
        self._delivered.extend(delivered)

    def failed(self, error: BaseException) -> None:
        # The first failure is the reason; the step stays ERROR however later batches went.
        if self._failure is None:
            self._failure = (str(error) or type(error).__name__)[:300]

    def close(self) -> None:
        if self._span is None:
            return
        fields: dict[str, Any] = {"input": "".join(self._given), "output": "".join(self._delivered)}
        tiers = _step_tiers(self._execution, _LlmStep.POST_TRANSLATION)
        if tiers:
            fields["metadata"] = tiers
        if self._failure is not None:
            fields.update(level="ERROR", status_message=self._failure)
        try:
            self._span.update(**fields)
            self._span.end()
        except Exception as e:  # pragma: no cover - tracing must never break the turn
            logger.debug("post_translation span close failed: %s", e)


class _ChatSink:
    """Chat's sink: English passed through or stream-translated in sentence batches.

    The Doctor persona is sanitised on both sides of translation: provenance
    labels in the English answer, and any that post-translation invents. In a
    session that used FodderInfo, an English line with a phone number no tool
    returned is dropped (agents/tools/contacts.py).
    Everything the caller receives is kept for the trace.
    """

    def __init__(
        self,
        turn: Turn,
        *,
        execution,
        deps,
        translate_to: str | None,
        is_stale: Optional[StalenessCheck] = None,
    ) -> None:
        # ``is_stale`` is unused: chat has no staleness check.
        self._persona = turn.persona
        self._translate_to = translate_to
        self._execution = execution
        self._max_output_chars = deps.response_max_chars
        self._species = deps.named_species if translate_to else None
        self._chunks: list[str] = []
        # Set before the agent runs, so its tools report what they returned.
        self._contacts = _contacts.track(turn.history)

    def stream(self, english):
        english = self._contacts.filter(english)
        if self._persona == "doctor":
            english = _sanitize_doctor_stream(english)
        out = _stream_to_client(
            english,
            translate_to=self._translate_to,
            max_output_chars=self._max_output_chars,
            execution=self._execution,
            output_chunks=self._chunks,
            root=_turn_root.get(),
            species=self._species,
        )
        if self._persona == "doctor":
            # Defence in depth: also remove a provenance label invented by
            # post-translation rather than present in the English answer.
            out = _sanitize_doctor_stream(out)
        return out

    def final_text(self) -> str | None:
        text = "".join(self._chunks) or None
        if text and self._translate_to and self._persona == "doctor":
            text = sanitize_doctor_answer(text)
        return text

    def outcome(self) -> str | None:
        # Chat's sink lets a failure propagate; run_turn records it as an error.
        return None


# turn.v1 names the delivery medium a pipeline (amul-telemetry telemetry/turn.v1.yaml).
_PIPELINE_BY_CHANNEL = {"web": "webapp", "whatsapp": "whatsapp"}
# The request's user_id when the client sends none (app/models/requests.py): not a user.
ANONYMOUS_USER = "anonymous"

# The turn's root span while its turn runs, for a step opened as the root's direct
# child while another step is the current span: the sink's post_translation span
# opens while the agent step is. None outside a turn and without tracing.
_turn_root: ContextVar[Any] = ContextVar("chat_turn_root", default=None)


class _ChatTelemetry:
    """Chat's turn telemetry: one turn.v1 root, named ``turn``, and how the turn went.

    Trace-level fields live on the root span only. ``propagate_attributes`` sets
    them on the current span and on every span opened inside its context, so it
    is entered and left before any step opens: a step that carried them would be
    a trace-level event, and a late one would rewrite the turn (amul-telemetry
    docs/TRANSFORM.md). The surface's Langfuse environment is the one thing
    propagated to every span (#422); it is not a trace-level field.

    What is known only at the end (the answer, the outcome, the tier that served)
    is written when the root closes, with the root as the current span again. A
    turn that ends as an error marks its root level ERROR with the reason: what the
    turn raised, else the path that answered it (``fail-closed``). The metadata and
    field names are built in this module on purpose: the turn.v1 contract test
    reads them from these calls.
    """

    def __init__(self, turn: Turn, *, pipeline_profile: str, pipeline_trace) -> None:
        self._turn = turn
        self._pipeline_profile = pipeline_profile
        self._pipeline_trace = pipeline_trace
        self._session_id_safe = (turn.session_id or "")[:200]
        self._output: str | None = None
        self._output_label: str | None = None
        self._outcome: str | None = None
        self._raised: BaseException | None = None

    @contextmanager
    def root(self):
        turn = self._turn
        user_info = turn.authenticated_user
        channel = turn.channel.channel.value
        # turn.v1 writes userId when it is known: the phone from the JWT (weburl-minted
        # tokens) over the query-param user_id, and none for an anonymous user.
        known_user = (user_info.get("phone") or user_info.get("sub")) if user_info else None
        effective_user_id = known_user or (turn.user_id if turn.user_id != ANONYMOUS_USER else None)
        effective_user_id = effective_user_id[:200] if effective_user_id else None
        source_lang = (turn.source_lang or "unknown").lower()[:200]
        target_lang = (turn.target_lang or "unknown").lower()[:200]
        metadata = turn_v1_metadata(
            pipeline=_PIPELINE_BY_CHANNEL.get(channel, channel),
            direction="inbound",
            # turn.v1 keeps the language's code; a client may send its name ("english").
            source_lang=LANG_CODES.get(source_lang, source_lang),
            target_lang=LANG_CODES.get(target_lang, target_lang),
            translation_mode="translated" if _translates_output(target_lang) else "direct",
            pipeline_profile=self._pipeline_profile,
            pipeline_flags=_pipeline_trace.compact_metadata(self._pipeline_trace).get("pipeline_flags"),
            persona=turn.persona,
            input_method=turn.input_method,
            # A farmer id is the phone the verified JWT carries, as the farmer context
            # and the loan tool read it; a query-param user id is not verified, and an
            # anonymous user has none. Voice sets it only for a signed-in caller.
            farmer_id=normalize_phone_to_mobile(user_info.get("phone")) if user_info else None,
        )
        environment = surface_environment("chat")
        client = get_langfuse_client() if get_langfuse_client else None
        with ExitStack() as stack:
            if propagate_attributes:
                # Every span of the turn lands in chat's environment (#422). Not a
                # trace-level field, so safe on every step.
                stack.enter_context(propagate_attributes(environment=environment))
            if client:
                # THE TURN ROOT SPAN. Without it, every observation opened during the
                # turn becomes its own top-level trace and trace-level writes are
                # dropped (#200). The root observation carries the same amul.* keys
                # as the trace.
                # Opened with the trace id the transport made for the turn, when it
                # made one (app/observability.py root_trace_id).
                with root_trace_id(turn.trace_id):
                    root = stack.enter_context(
                        client.start_as_current_observation(name=TURN_ROOT, as_type="span", metadata=metadata)
                    )
                stack.callback(_turn_root.reset, _turn_root.set(root))
            if propagate_attributes:
                # Trace-level fields, on the root only: set on the current span (the
                # root) and left before any step opens.
                with propagate_attributes(
                    environment=environment,
                    session_id=self._session_id_safe,
                    user_id=effective_user_id,
                    metadata=metadata,
                ):
                    pass
            if client:
                try:
                    # The raw question. turn.v1's input is the text itself; the
                    # channel, languages and persona are amul.* keys.
                    client.set_current_trace_io(input=turn.query)
                except Exception as e:
                    logger.warning("Langfuse: failed to set trace input: %s", e)
            try:
                yield
            except BaseException as exc:
                # Kept for the reason an error turn's root gives; how the turn ended
                # is the outcome run_turn recorded, so a hang-up stays cancelled.
                self._raised = exc
                raise
            finally:
                self._close(client, environment)

    def _close(self, client, environment: str) -> None:
        """What the turn knows only at its end, written on the root, which is the
        current span again here. Best-effort, and synchronous: this runs in a
        finally that can execute during GeneratorExit."""
        if not client:
            return
        try:
            fields = turn_v1_fields(outcome=self._outcome, served_tier=_agent_served_tier(self._pipeline_trace))
            if fields and propagate_attributes:
                with propagate_attributes(environment=environment, metadata=fields):
                    pass
            if self._output is not None:
                _record_trace_output(self._output, "turn")
            if self._outcome == "error":
                # turn.v1: level ERROR and the reason whenever the outcome is error.
                client.update_current_span(level="ERROR", status_message=self._error_reason())
        except Exception as e:
            logger.warning("Langfuse: failed to close the turn root: %s", e)

    def _error_reason(self) -> str:
        """Why the turn ended as an error: what it raised, else the path that answered it."""
        if self._raised is not None:
            return (str(self._raised) or type(self._raised).__name__)[:300]
        return self._output_label or "the turn ended without an answer"

    def record_output(self, text: str, label: str) -> None:
        # Kept until the root closes: writing it now would put a trace-level field
        # on whichever step is open (the agent's, for the final answer).
        self._output = text
        self._output_label = label

    def record_outcome(self, outcome: str) -> None:
        self._outcome = outcome
        _record_turn_outcome(outcome, self._session_id_safe)


def _translates_output(target_lang: str) -> bool:
    """Whether the sink translates the agent's English for this target language, as
    ``run_turn`` decides it: an Indian language whose kill switch is on."""
    return target_lang in INDIAN_LANGUAGES and target_lang not in _disabled_chat_langs()


def _agent_served_tier(pipeline_trace) -> str | None:
    """The tier that produced the answer, as ``route[index]``; None until the agent ran."""
    try:
        return _pipeline_trace.step_metadata(pipeline_trace, _LlmStep.AGENT).get("amul.served_tier")
    except Exception as e:  # pragma: no cover - tracing must never break the turn
        logger.debug("served tier unavailable: %s", e)
        return None


def _step_tiers(execution, step) -> dict[str, str]:
    """turn.v1's tier metadata for one step (``amul.configured_tier``, ``amul.served_tier``,
    ``amul.attempts``), from what the walker recorded on the turn's pipeline trace;
    ``{}`` when nothing was."""
    try:
        return _pipeline_trace.step_metadata(execution.begin_trace(), step)
    except Exception as e:  # pragma: no cover - tracing must never break the turn
        logger.debug("step tiers unavailable for %s: %s", step, e)
        return {}


def _current_trace_context(client) -> dict[str, str] | None:
    """The current span as a Langfuse ``trace_context``, for a step opened later
    outside it; None without tracing or a span."""
    if client is None:
        return None
    try:
        trace_id = client.get_current_trace_id()
        span_id = client.get_current_observation_id()
    except Exception as e:  # pragma: no cover - tracing must never break the turn
        logger.debug("trace context unavailable: %s", e)
        return None
    if not trace_id or not span_id:
        return None
    return {"trace_id": trace_id, "parent_span_id": span_id}


class _NoTelemetry:
    """For a surface that sets no telemetry, such as a test surface: no root span
    is opened and nothing is recorded."""

    @contextmanager
    def root(self):
        yield

    def record_output(self, text: str, label: str) -> None:
        pass

    def record_outcome(self, outcome: str) -> None:
        pass


_NO_TELEMETRY = _NoTelemetry()


async def _identity_classifier(turn: Turn) -> ClassifierResult | None:
    """"Who are you?" — answered from a template, without moderation or the agent.

    Skipped when either language's kill switch is off, so a disabled language
    stays on the English-passthrough path like the rest of its turn.
    """
    disabled_langs = _disabled_chat_langs()
    if turn.source_lang.lower() in disabled_langs or turn.target_lang.lower() in disabled_langs:
        return None
    if not is_identity_query(turn.query):
        return None
    response = (
        build_doctor_identity_response(turn.source_lang, turn.target_lang, turn.query)
        if turn.persona == "doctor"
        else build_identity_profile_table(turn.source_lang, turn.target_lang, turn.query)
    )
    logger.debug("request_id=%s identity_short_circuit=True", turn.session_id)
    return ClassifierResult(
        canned_text=response,
        label="identity",
        # One of only two chat exit paths that persist history (the other is
        # normal completion) — see docs/channel-seam-design.md.
        history_pair=(
            ModelRequest(parts=[UserPromptPart(content=turn.query)]),
            ModelResponse(parts=[TextPart(content=response)]),
        ),
    )


async def _chat_agent_input(
    turn: Turn,
    pretranslated: Pretranslated,
    *,
    execution,
    scheduler: DeferredScheduler,
    translate_to: Optional[str],
    background: Optional[TurnBackground] = None,
    is_stale: Optional[StalenessCheck] = None,
    prefetched: Optional[asyncio.Future] = None,
) -> AgentInput | ClassifierResult:
    """Chat's agent input, for ``SurfaceProfile.agent_input``.

    Runs moderation before the agent starts: a query it rejects is declined.
    One it cannot check because its tiers are down (timeout, connection, 5xx,
    429, OOM, budget) goes on to the agent without a verdict; output it cannot parse,
    an unknown error, or the chat pipeline file's ``moderation_fail_open:
    false`` gets the fail-closed line instead. A valid farmer query also
    schedules its suggestions. Moderation reads only the query, so it does
    not wait for the farmer context: that is ``prefetched``, already loading
    since run_turn started it (``_chat_prefetch``), and is awaited only once
    moderation has let the query through, to build the turn's FarmerContext.
    Called without it (outside run_turn) the farmer context is loaded there.
    Chat has no background set or staleness check.
    """
    session_id = turn.session_id
    target_lang = turn.target_lang
    user_info = turn.authenticated_user
    history = turn.history
    persona = turn.persona
    request_id = session_id
    session_id_safe = (session_id or "")[:200]
    active_agent = doctor_agent if persona == "doctor" else agrinet_agent
    active_moderation_agent = doctor_moderation_agent if persona == "doctor" else moderation_agent
    # Model selection is resolved by the unified pipeline (the only path): the
    # agent + moderation handles, the provider, and the display model name all
    # come from the resolved primary tier for this session's profile. For the
    # current env this is the same provider/base_url/model the removed
    # get_model_for_variant returned, generalized to the weighted split.
    request_model_name = execution.info(_LlmStep.AGENT).model_name
    disabled_langs = _disabled_chat_langs()

    def localize_system_text(text_en: str):
        return _localize_system_text(
            text_en,
            target_lang=target_lang,
            disabled_langs=disabled_langs,
            execution=execution,
            max_output_chars=turn.channel.response_max_chars,
            request_id=request_id,
        )

    message_pairs = "\n\n".join(format_message_pairs(history, 3))
    if message_pairs:
        last_response = f"**Conversation**\n\n{message_pairs}\n\n---\n\n"
    else:
        last_response = ""

    # Set once moderation answers: a failure before that is "no verdict" and may
    # fail open; one after it (e.g. localizing a decline) never lets a rejected
    # query through.
    moderation_data = None
    # How each tier attempt failed (app.llm_core.outage): the fail-open decision
    # reads them all, since the last error alone can hide an outage before it.
    attempt_failures: list[str] = []

    async def _moderate(target):
        try:
            return await active_moderation_agent.run(
                user_message, model=target.handle, **target.agent_settings()
            )
        except asyncio.CancelledError:
            # The walker's tier deadline cancels the attempt (it then raises
            # TimeoutError). A caller hang-up cancels the whole turn instead, and
            # then nothing reads this.
            attempt_failures.append(_outage.OUTAGE)
            raise
        except Exception as exc:
            attempt_failures.append(_outage.failure_kind(exc, managed=target.kind == "managed"))
            raise
    try:
        # The query as the agent's user message puts it, before any SHC context
        # is added: what moderation has always been given. Nothing in it comes
        # from the farmer context, which is why moderation need not wait for it.
        user_message = f"{last_response}{FarmerContext(query=pretranslated.query).get_user_message()}"
        _lf_mod = get_langfuse_client() if get_langfuse_client else None
        # The turn's root, the current span until moderation opens. The suggestions
        # step runs after the response, when the root has closed, and nests under it.
        turn_root = _current_trace_context(_lf_mod)
        _mod_obs_ctx = (
            _lf_mod.start_as_current_observation(
                # turn.v1's moderation step; distinct from pydantic-ai's "Moderation Agent run" span under it.
                name="moderation",
                as_type="generation",
                input={
                    # Actual model the moderation_agent.run uses below
                    # (gemma for OSS, legacy model otherwise) — not LLM_MODEL_NAME,
                    # which mislabeled OSS gemma moderation as gpt in dashboards.
                    "model_name": request_model_name,
                    "query": user_message,
                    "session_id": session_id_safe,
                },
                model=request_model_name,
            )
            if _lf_mod
            else nullcontext()
        )
        with _mod_obs_ctx as mod_obs:
            moderation_run = await execution.run_adapter(_LlmStep.MODERATION, _moderate)
            moderation_data = moderation_run.output
            logger.debug(
                "request_id=%s moderation_category=%s moderation_action=%s",
                request_id,
                moderation_data.category,
                moderation_data.action,
            )
            if mod_obs is not None:
                # turn.v1's moderation output: rejected and category, and chat's
                # model's action ("allow", or the decline text) under its own name.
                # turn.v1's reason is a model's reason, which chat's model does not
                # give (voice's does), so chat sends none.
                mod_obs.update(
                    output={
                        "rejected": moderation_data.category != "valid_agricultural",
                        "category": moderation_data.category,
                        "action": moderation_data.action,
                    },
                    metadata=_pipeline_trace.step_metadata(execution.begin_trace(), _LlmStep.MODERATION),
                )
            # Generate suggestions after moderation passes
            if moderation_data.category == "valid_agricultural" and persona == "farmer":
                logger.debug(f"Triggering suggestions generation for session {session_id}")
                try:
                    suggestions_cache_key = f"suggestions_{session_id}_{target_lang}"
                    status_key = f"{suggestions_cache_key}:pending"
                    # Mark pending and clear stale suggestions so callers wait for fresh output.
                    if not turn.interactive_milk:
                        await set_cache(status_key, True, ttl=SUGGESTIONS_PENDING_TTL)
                        await cache.delete(suggestions_cache_key)
                    # Deferred, never inline: suggestions read the history
                    # this turn has not written yet.
                    suggestion_args = (session_id, target_lang, execution, turn_root)
                    if turn.interactive_milk:
                        suggestion_args += (turn.history_session_id,)
                    scheduler.schedule(create_suggestions, *suggestion_args)
                except Exception as e:
                    logger.warning(
                        "Error adding suggestions task: %s", type(e).__name__,
                        extra={"event": "suggestions_schedule_failed", "step": "suggestions",
                               "error_type": type(e).__name__},
                    )
            elif moderation_data.category != "valid_agricultural":
                # Hard gate: do not run retrieval/answer agent for moderated non-agricultural requests.
                decline_text = (moderation_data.action or "").strip() or (
                    "I can only answer agriculture and livestock related questions."
                )
                decline_text = await localize_system_text(decline_text)
                logger.debug(
                    "request_id=%s moderation_blocked=True response_preview=%s",
                    request_id,
                    decline_text[:160],
                )
                # The decline IS the turn's answer, and run_turn records it as the
                # trace output. Without that the chat export records the turn as
                # a blank answer (~470 rows on 2026-08-06).
                # Moderation ran and refused the query: moderation_rejected, as
                # voice records it (turn.v1's refused_or_blocked class), so a
                # rejection rate means the same on both. Not an error: that
                # inflated the error rate by one row per moderated query.
                return ClassifierResult(
                    canned_text=decline_text, label="moderation decline", outcome="moderation_rejected"
                )
            moderation_str = str(moderation_data)
    except Exception as e:
        if (
            moderation_data is None
            and _outage.tiers_were_down(attempt_failures)
            and runtime.surface_setting("chat", "moderation_fail_open", True)
        ):
            # Moderation's tiers were down: an attempt failed on a timeout,
            # connection, 5xx, 429, OOM or an exhausted budget, and none on bad
            # output. Refusing here turned each such turn into "unavailable";
            # the agent's own prompt keeps it to the helpline's topics, so the turn
            # goes on without a verdict. Output moderation could not parse and
            # unknown errors still fail closed below: a reply that breaks the
            # schema may be the query steering the model.
            logger.warning(
                "moderation gave no verdict; failing open: %s", type(e).__name__,
                extra={"event": "moderation_failed_open", "step": "moderation", "error_type": type(e).__name__},
            )
            moderation_str = None
        else:
            logger.error(
                "moderation failed: %s", type(e).__name__,
                extra={"event": "moderation_failed", "step": "moderation", "error_type": type(e).__name__},
            )
            fail_closed_message = await localize_system_text(GENERIC_UNAVAILABLE_MESSAGE_EN)
            logger.debug(
                "request_id=%s moderation_blocked=True reason=moderation_error response_preview=%s",
                request_id,
                fail_closed_message[:160],
            )
            # Deliberately NOT "success": moderation itself failed, the farmer
            # got a placeholder instead of an answer, and that belongs in the
            # error rate. The trace output is still recorded so the export shows
            # what the farmer actually saw rather than a blank row.
            log_context.set_turn_reason("moderation_failed")
            return ClassifierResult(canned_text=fail_closed_message, label="fail-closed", outcome="error")

    farmer_context = (
        await prefetched
        if prefetched is not None
        else await _load_farmer_context(persona, user_info, request_id)
    )
    deps = _build_deps(
        query=pretranslated.query,
        session_id=session_id,
        # Agent responds in English when the answer is translated for the caller.
        lang_code="en" if translate_to else pretranslated.lang,
        persona=persona,
        channel=turn.channel,
        user_info=user_info,
        farmer_context=farmer_context,
    )
    deps.update_moderation_str(moderation_str)
    deps.interactive_milk = turn.interactive_milk
    deps.milk_context = turn.milk_context
    if moderation_data is None:
        deps.mark_moderation_unverified()

    if persona == "farmer":
        shc_context, memory_context = await asyncio.gather(
            get_session_shc_context(session_id, deps.mobile),
            fetch_memory_context(
                deps.mobile,
                pretranslated.query,
                allowed=deps.memory_read_allowed,
            ),
        )
        deps.soil_health_card_context = shc_context or ""
        deps.memory_context = memory_context or ""
    user_message = deps.get_user_message()
    logger.debug(
        "running_agent=True query_chars=%s private_shc_context=%s memory_used=%s",
        len(deps.query or ""),
        bool(deps.soil_health_card_context),
        bool(deps.memory_context),
    )

    # Run the main agent
    # Strip prior-turn tool calls + their search_documents results from the
    # replayed history. The agent re-searches fresh every turn, so the only
    # effect of keeping them was dragging old RAG chunks forward and bloating
    # prefill (the gemma 10k history budget was mostly stale doc text). The
    # current turn's search is unaffected — it runs live inside the agent
    # loop, not via message_history. Suggestions already runs this way.
    trimmed_history = trim_history(
        history,
        max_tokens=execution.capabilities.history_max_tokens,
        include_system_prompts=False,
        include_tool_calls=False
    )

    logger.debug("Trimmed history length: %s messages", len(trimmed_history))
    deps.named_species = named_species(deps.query, trimmed_history)

    agent_step: list = []

    @contextmanager
    def observe():
        """turn.v1's agent step, as voice's: the question the agent is asked in (English
        when the answer is translated), its own answer out (``after_run`` writes it,
        inside this), pydantic-ai's "Amul AI Agent run" span and the tool spans under
        it. The persona is on the root, the moderation action on its step and the
        model on the generations. The tier that served and the attempts it took are
        known once the stream ends, so they are written when the observation closes.
        ``run_turn`` is handed None so the step's output stays the agent's."""
        _lf_ag = get_langfuse_client() if get_langfuse_client else None
        if not _lf_ag:
            yield None
            return
        # An AGENT observation, as turn.v1 declares the step.
        with _lf_ag.start_as_current_observation(name="agent", as_type="agent", input=pretranslated.query) as agent_obs:
            agent_step.append(agent_obs)
            try:
                yield None
            finally:
                try:
                    step = _pipeline_trace.step_metadata(execution.begin_trace(), _LlmStep.AGENT)
                    if step:
                        agent_obs.update(metadata=step)
                except Exception as e:  # pragma: no cover - tracing must never break the turn
                    logger.warning("Langfuse: failed to record the agent step's tier: %s", e)

    def after_run(new_messages) -> None:
        """The agent's own answer, before any translation, on its step."""
        for agent_obs in agent_step:
            try:
                agent_obs.update(output=_agent_text(new_messages))
            except Exception as e:  # pragma: no cover - tracing must never break the turn
                logger.warning("Langfuse: failed to record the agent's answer: %s", e)

    return AgentInput(
        agent=active_agent,
        prompt=user_message,
        message_history=trimmed_history,
        deps=deps,
        history=history,
        observe=observe,
        after_run=after_run,
        max_output_ceiling=DOCTOR_MAX_OUTPUT_TOKENS if active_agent is doctor_agent else None,
    )


def _agent_text(new_messages) -> str:
    """The text the agent answered with, as its new messages hold it (as voice reads it)."""
    return "".join(
        part.content
        for message in new_messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, TextPart)
    ).strip()


def _failure_reply(turn: Turn) -> str:
    """Chat's failure reply in the turn's language; English for a language that
    is switched off or has no line."""
    lang = (turn.target_lang or "").strip().lower()
    if lang in _disabled_chat_langs():
        return GENERIC_UNAVAILABLE_MESSAGE_EN
    return _UNAVAILABLE_MESSAGE_BY_LANG.get(lang, GENERIC_UNAVAILABLE_MESSAGE_EN)


#: Chat's reply budget. The first byte must reach the farmer before the edge
#: gives up at 60 s (the client closes at ~59.96 s and the ingress read timeout
#: is 60 s), so the failure reply needs a few seconds of margin under that. 45 s
#: cut 3-4% of chat turns at the 30 Nov 2026 morning peak that would have been
#: answered at 45-60 s.
CHAT_REPLY_BUDGET_SECONDS = 57.0

#: The chat surface's population of the seam. Chat is the degenerate case: one
#: classifier where voice has six.
CHAT_SURFACE = SurfaceProfile(
    surface=Surface.CHAT,
    classifiers=(_identity_classifier,),
    sink=_ChatSink,
    telemetry=_ChatTelemetry,
    pretranslation=_chat_pretranslation,
    agent_input=_chat_agent_input,
    disabled_languages=_disabled_chat_langs,
    prefetch=_chat_prefetch,
    failure_reply=_failure_reply,
    reply_budget_seconds=CHAT_REPLY_BUDGET_SECONDS,
)


class _BackgroundTasksScheduler:
    """``DeferredScheduler`` over FastAPI's BackgroundTasks.

    Starlette runs them once the response — streaming or not — has finished,
    i.e. after the turn has written its history.
    """

    def __init__(self, background_tasks: BackgroundTasks) -> None:
        self._background_tasks = background_tasks

    def schedule(self, fn, /, *args) -> None:
        self._background_tasks.add_task(fn, *args)


# How the client says the question was entered (amul-telemetry#38): typed, speech_to_text,
# home_question, faq or suggestion. A plain name is kept as sent, so a value the registry
# does not list yet still reaches the store instead of being lost; anything else is not
# recorded, and the turn goes on.
_INPUT_METHOD = re.compile(r"[a-z][a-z_]{0,31}")


def _input_method(value: Optional[str]) -> Optional[str]:
    method = (value or "").strip().lower()
    if _INPUT_METHOD.fullmatch(method):
        return method
    if method:
        logger.warning("Chat input_method not recorded: not a plain name (%d chars)", len(method))
    return None


async def stream_chat_messages(
    query: str,
    session_id: str,
    source_lang: str,
    target_lang: str,
    channel: str,
    user_id: str,
    history: list,
    user_info: dict,
    background_tasks: BackgroundTasks,
    persona: ChatPersona = "farmer",
    history_session_id: str | None = None,
    artifact_sink: list[dict[str, Any]] | None = None,
    emit_artifact_frames: bool = True,
    input_method: str | None = None,
    trace_id: str | None = None,
) -> AsyncGenerator[str, None]:
    """The chat transport's adapter over ``run_turn``.

    Composes the turn — request values into a ``Turn``, FastAPI's
    BackgroundTasks behind the deferred-work scheduler — then renders each
    emission onto the chat wire: text as-is; artifacts into ``artifact_sink``
    (the non-streaming JSON body) and, when streaming, as the terminal frame.
    Chat has no side channel and no consumer for the agent-activity signal.
    """
    turn = Turn(
        query=query,
        session_id=session_id,
        source_lang=source_lang,
        target_lang=target_lang,
        user_id=user_id,
        authenticated_user=MappingProxyType(dict(user_info or {})),
        history=tuple(history),
        history_session_id=history_session_id or session_id,
        # The turn's channel profile: what differs between delivery channels,
        # resolved once here rather than re-derived at each use site.
        channel=_profile_for(channel),
        persona=persona,
        input_method=_input_method(input_method),
        trace_id=trace_id,
    )
    scheduler = _BackgroundTasksScheduler(background_tasks)
    # aclosing: when the caller closes THIS generator (a hang-up), the turn is
    # closed with it, synchronously, so it records "cancelled" and unwinds its
    # root span now rather than whenever the event loop finalises it. The
    # response layer guarantees that close; see app/routers/chat.py.
    async with aclosing(run_turn(turn, CHAT_SURFACE, scheduler=scheduler)) as emissions:
        async for emission in emissions:
            try:
                chunks = _render_chat_emission(emission, artifact_sink, emit_artifact_frames)
            except Exception as exc:
                # Rendering failed: the turn failed, the caller did not leave.
                # Raise it inside run_turn so its outcome guard records "error";
                # letting aclosing close the turn would inject GeneratorExit and
                # record the failure as "cancelled".
                await emissions.athrow(exc)
                raise
            for chunk in chunks:
                yield chunk


def _render_chat_emission(
    emission: Emission,
    artifact_sink: list[dict[str, Any]] | None,
    emit_artifact_frames: bool,
) -> tuple[str, ...]:
    """What one emission becomes on the chat wire: zero or one chunk."""
    if isinstance(emission, TextEmission):
        return (emission.text,)
    if isinstance(emission, ArtifactEmission):
        if artifact_sink is not None:
            artifact_sink.extend(emission.artifacts)
        if emit_artifact_frames and emission.artifacts:
            return (encode_chat_artifacts(emission.artifacts),)
        return ()
    if isinstance(emission, (AgentActivityEmission, SideChannelEmission)):
        # Chat has no side channel and no consumer for the commit signal.
        return ()
    # A new emission kind must be handled here, not silently dropped: dropping
    # unknown output is exactly how telephony liveness would have died in the merge.
    raise TypeError(f"chat adapter cannot render emission {emission!r}")


def _log_turn_end(
    state: log_context.TurnState, outcome: str, answered: bool, error: BaseException | None
) -> None:
    """Count the turn in turn_outcome_total and log a turn that did not complete.

    A chat stream that dies mid-answer is still an HTTP 200, so this line and
    the counter are where a cut, empty or failed turn shows. A reason another
    path set (``log_context.set_turn_reason``) wins over success/empty_answer.
    Never raises."""
    try:
        surface = state.surface
        duration_ms = int((time.perf_counter() - state.started) * 1000)
        if outcome == "cancelled":
            metrics.record_turn_outcome(surface, "cancelled", "client_disconnect")
            logger.warning(
                "turn cancelled: client disconnected before the answer completed",
                extra={"event": "turn_cancelled", "step": "turn", "outcome": "cancelled",
                       "error_type": "client_disconnect", "duration_ms": duration_ms, "answered": answered},
            )
            return
        if state.reason:
            reason, error_type = state.reason, state.reason
        elif outcome == "error":
            reason = "stream_error"
            error_type = type(error).__name__ if error is not None else "sink_failed"
        elif outcome == "success" and not answered:
            reason, error_type = "empty_answer", "empty_answer"
        else:
            metrics.record_turn_outcome(surface, "success", "")
            return
        metrics.record_turn_outcome(surface, "error", reason)
        if error is not None:
            try:  # the request middleware then skips its own line for it
                error._amul_logged = True  # type: ignore[attr-defined]
            except Exception:
                pass
        logger.error(
            "turn failed: %s", reason,
            exc_info=(type(error), error, error.__traceback__) if error is not None else None,
            extra={"event": "turn_failed", "step": "turn", "outcome": "error", "reason": reason,
                   "error_type": error_type, "duration_ms": duration_ms, "answered": answered},
        )
    except Exception:
        pass


async def run_turn(
    turn: Turn,
    surface: SurfaceProfile,
    *,
    scheduler: DeferredScheduler,
    side_channel: Optional[SideChannelSender] = None,
    is_stale: Optional[StalenessCheck] = None,
    history_writer=None,
    configure_deps=None,
    finalize=None,
) -> AsyncGenerator[Emission, None]:
    """One turn, transport-free.

    Opens and closes exactly one root span, records how the turn ended on every
    exit path, runs the surface's pre-turn classifiers before anything is
    spawned, and yields ``Emission`` values for the transport adapter to render.
    Deferred work goes through ``scheduler``; private documents leave only as an
    ``ArtifactEmission``.

    ``side_channel`` and ``is_stale`` are wired where the turn is composed, like
    the scheduler. A surface's liveness speaks through the first. The second is
    asked before the turn commits anything (a classifier's answer, the gate's,
    the history write), and a stale turn stops there; the sink is given it too,
    to stop mid-answer. Chat passes neither.

    AG-UI supplies a history writer and finalizer to commit history with its UI
    state before this turn's trace closes. configure_deps attaches its private
    tool context. Other transports retain the default execution and persistence.
    """
    started_at = time.monotonic()
    session_id = turn.session_id
    target_lang = turn.target_lang
    user_info = turn.authenticated_user
    history = turn.history
    message_history_session_id = turn.history_session_id

    execution = await llm_core.context(session_id, surface=surface.surface.value)
    deadline = _reply_deadline(surface, started_at, execution)
    pipeline_profile = execution.profile_name
    # The surface's own history retention, when its pipeline file sets one.
    ttl_kw = history_ttl(surface.surface.value)
    # Open the per-turn pipeline-config tracer and hold the EXPLICIT instance.
    # Populate the static fields directly and pass the trace state explicitly
    # across Starlette's StreamingResponse async-generator boundary.
    try:
        pt = execution.begin_trace()
    except Exception as _pt_exc:  # pragma: no cover - tracing must never break the turn
        logger.debug("pipeline_config populate skipped: %s", _pt_exc)
        pt = _pipeline_trace.begin(pipeline_profile)
    # The turn's one root span, its stamps and how the turn ended come from the
    # surface: chat's is chat.turn.v1, voice's will be voice.turn.v1.
    telemetry = (
        surface.telemetry(turn, pipeline_profile=pipeline_profile, pipeline_trace=pt)
        if surface.telemetry is not None
        else _NO_TELEMETRY
    )

    writes = external_writes.begin_turn()
    turn_log = log_context.begin_turn(
        surface.surface.value,
        session_id,
        turn_id=turn.trace_id,
        trace_id=turn.trace_id or getattr(turn.call, "trace_id", None),
    )
    with telemetry.root():
        # ONE exit point for the turn. Without this, an outcome is recorded only
        # on normal completion: a client disconnect or an exception leaves the
        # trace with no output and no signal at all, which is #179's B2. It lives
        # in run_turn, not the adapter, so every surface's turn carries it.
        _turn_outcome = "error"
        raised = False
        turn_error: BaseException | None = None
        # Whether the caller got any non-blank answer text (an empty answer is a
        # failure even when nothing raised).
        answered = False
        background = None
        liveness = None
        prefetched = None
        # What the sink has handed the caller, for a turn that stops before its
        # answer is recorded (a hang-up or a failure mid-answer): turn.v1's output
        # is the answer as delivered. None once the sink's own record is taken.
        delivered: list[str] | None = []
        # The failure reply, when the turn failed before it was answered.
        failure_text: str | None = None
        try:
            # Resolve the surface's per-language kill switches before any response
            # path. This keeps deterministic short-circuits and tool language
            # selection in the same English-passthrough mode as the translation
            # pipeline. They are chat's settings: a voice call isn't switched off.
            disabled_langs = surface.disabled_languages() if surface.disabled_languages else set()
            request_id = session_id

            # The pre-turn classifier chain: runs before anything is spawned, so a
            # match has nothing to cancel. First match answers the turn.
            for classify in surface.classifiers:
                short_circuit = await classify(turn)
                if short_circuit is None:
                    continue
                stale = await _stale_outcome(is_stale, f"before_{short_circuit.label}_response")
                if stale is not None:
                    _turn_outcome = stale
                    return
                telemetry.record_output(_heard(short_circuit), short_circuit.label)
                await _write_short_circuit_history(
                    history, short_circuit, message_history_session_id, request_id, ttl_kw, history_writer
                )
                # A short-circuit that answered the farmer is a completed turn, not
                # an error. `_turn_outcome` defaults to "error" so that an exit we
                # did not anticipate is loud; every exit that DID answer has to say
                # so on its way out.
                _turn_outcome = short_circuit.outcome
                answered = bool((short_circuit.canned_text or "").strip())
                yield TextEmission(short_circuit.canned_text, raw=short_circuit.raw)
                if short_circuit.raw_tail:
                    yield TextEmission(short_circuit.raw_tail, raw=True)
                return

            # What the caller hears while the model works starts here, for the
            # same reason, and stops before the first thing they hear.
            if surface.liveness is not None and side_channel is not None:
                liveness = surface.liveness(
                    turn, started_at=started_at, send=side_channel, is_stale=is_stale
                )

            # A surface's background checks start here: after the classifiers, so
            # a match has nothing to cancel, and before everything else, so they
            # run alongside it. Chat has none.
            if surface.background is not None:
                background = surface.background(turn, execution=execution)

            # A read the agent input needs starts here too, for the same reasons:
            # it runs alongside pretranslation and the agent input's own work
            # (chat's moderation) instead of before them. Chat's is the farmer
            # context; voice has none.
            if surface.prefetch is not None:
                prefetched = asyncio.create_task(surface.prefetch(turn))

            if surface.pretranslation is None:
                raise TypeError(f"surface {surface.surface.value!r} reached pretranslation without one")
            stale = await _stale_outcome(is_stale, "before_query_pretranslation")
            if stale is not None:
                _turn_outcome = stale
                return
            pretranslated = await _by_deadline(
                surface.pretranslation(turn, execution=execution, background=background), deadline, writes
            )
            if isinstance(pretranslated, ClassifierResult):
                # An answer instead of a query for the agent: said like the gate's.
                stale = await _stale_outcome(is_stale, f"before_{pretranslated.label}_response")
                if stale is not None:
                    _turn_outcome = stale
                    return
                if liveness is not None:
                    await liveness.stop()
                    liveness = None
                telemetry.record_output(_heard(pretranslated), pretranslated.label)
                await _write_short_circuit_history(
                    history, pretranslated, message_history_session_id, request_id, ttl_kw, history_writer
                )
                _turn_outcome = pretranslated.outcome
                answered = bool((pretranslated.canned_text or "").strip())
                yield TextEmission(pretranslated.canned_text, raw=pretranslated.raw)
                if pretranslated.raw_tail:
                    yield TextEmission(pretranslated.raw_tail, raw=True)
                return
            needs_output_translation = (
                target_lang.lower() in INDIAN_LANGUAGES
                and target_lang.lower() not in disabled_langs
            )
            # Set when the agent answers in English and the sink translates.
            translate_to = target_lang if needs_output_translation else None
            if surface.agent_input is None:
                raise TypeError(f"surface {surface.surface.value!r} reached the agent without an agent input")
            # Only a surface that sets a prefetch is handed one (chat's).
            prefetch_kw = {} if prefetched is None else {"prefetched": prefetched}
            agent_input = await _by_deadline(
                surface.agent_input(
                    turn,
                    pretranslated,
                    execution=execution,
                    scheduler=scheduler,
                    translate_to=translate_to,
                    background=background,
                    is_stale=is_stale,
                    **prefetch_kw,
                ),
                deadline,
                writes,
            )
            if isinstance(agent_input, ClassifierResult):
                # An answer instead of the agent's (chat's moderation decline):
                # said like the gate's.
                stale = await _stale_outcome(is_stale, f"before_{agent_input.label}_response")
                if stale is not None:
                    _turn_outcome = stale
                    return
                if liveness is not None:
                    await liveness.stop()
                    liveness = None
                telemetry.record_output(_heard(agent_input), agent_input.label)
                await _write_short_circuit_history(
                    history, agent_input, message_history_session_id, request_id, ttl_kw, history_writer
                )
                _turn_outcome = agent_input.outcome
                answered = bool((agent_input.canned_text or "").strip())
                yield TextEmission(agent_input.canned_text, raw=agent_input.raw)
                if agent_input.raw_tail:
                    yield TextEmission(agent_input.raw_tail, raw=True)
                return

            if surface.sink is None:
                raise TypeError(f"surface {surface.surface.value!r} reached the agent without a sink")
            if configure_deps is not None:
                configure_deps(agent_input.deps)
            sink = surface.sink(
                turn,
                execution=execution,
                deps=agent_input.deps,
                translate_to=translate_to,
                is_stale=is_stale,
            )

            with agent_input.observe():
                # ── ONE agent-streaming path ─────────────────────────────────
                # Collapsed from the three duplicated blocks (fallback / anthropic
                # .iter / openai .run_stream) into a single token stream parameterized
                # by the resolved tier's provider+model, plus a single downstream that
                # sentence-batches + stream-translates (or passes English through). The
                # disconnect-safe first-token-commit primitives are reused verbatim.
                new_messages: list = []
                # Only a surface that sets limits passes them (voice's).
                limits = {} if agent_input.usage_limits is None else {"usage_limits": agent_input.usage_limits}
                if agent_input.max_output_ceiling is not None:
                    limits["max_output_ceiling"] = agent_input.max_output_ceiling

                english_src = execution.stream(
                    agent_input.agent,
                    agent_input.prompt,
                    message_history=agent_input.message_history,
                    deps=agent_input.deps,
                    new_messages=new_messages,
                    **limits,
                )

                if background is not None:
                    gated, english_src = await _by_deadline(
                        _gate_first_chunk(english_src, background), deadline, writes
                    )
                    if gated is not None:
                        stale = await _stale_outcome(is_stale, f"before_{gated.label}_response")
                        if stale is not None:
                            _turn_outcome = stale
                            return
                        if liveness is not None:
                            await liveness.stop()
                            liveness = None
                        telemetry.record_output(_heard(gated), gated.label)
                        await _write_short_circuit_history(
                            history, gated, message_history_session_id, request_id, ttl_kw, history_writer
                        )
                        _turn_outcome = gated.outcome
                        answered = bool((gated.canned_text or "").strip())
                        yield TextEmission(gated.canned_text, raw=gated.raw)
                        if gated.raw_tail:
                            yield TextEmission(gated.raw_tail, raw=True)
                        return

                async with aclosing(sink.stream(english_src)) as answer:
                    heard = False
                    while True:
                        try:
                            # The budget runs until the caller gets text.
                            _out = await _by_deadline(anext(answer), None if heard else deadline, writes)
                        except StopAsyncIteration:
                            break
                        except ReplyBudgetExceeded:
                            raise
                        except Exception as exc:
                            raise _AnswerFailed(str(exc)) from exc
                        # A blank chunk is not heard, so the caller is still waiting.
                        if _out.strip():
                            heard = answered = True
                            if liveness is not None:
                                await liveness.stop()
                                liveness = None
                        # Raw: the sink has already prepared it for the surface.
                        delivered.append(_out)
                        yield TextEmission(_out, raw=True)
                if agent_input.after_run is not None:
                    agent_input.after_run(new_messages)

                # Record trace output: what the caller received, as the sink saw it.
                trace_output = sink.final_text()
                if trace_output:
                    telemetry.record_output(trace_output, "final")
                delivered = None
                sink_outcome = sink.outcome()

            # Rich provider documents are deliberately emitted only after the
            # model/translation/trace pipeline is finished. They are not model
            # output and must never enter TTS, prompt history, or trace bodies.
            # They leave the turn only as an emission; how they reach the caller
            # (terminal SSE frame, JSON array, never spoken) is the adapter's call.
            chat_artifacts = agent_input.deps.take_chat_artifacts()
            if chat_artifacts:
                yield ArtifactEmission(artifacts=tuple(chat_artifacts))

            # A last raw line after the answer: voice's hang-up token when the
            # agent said the conversation is closing. Said after the trouble line
            # too, when the sink caught a failure, so the call still ends.
            closing = agent_input.closing_line(new_messages) if agent_input.closing_line else None
            if closing:
                stale = await _stale_outcome(is_stale, "before_goodbye")
                if stale is not None:
                    _turn_outcome = stale
                    return
                telemetry.record_output(closing, "closing")
                # A closing that says something (the heat-alert booking line) is an
                # answer; the bare hang-up token is not.
                from app.voice.classifiers import TELEPHONY_TERMINATE_CALL_TOKEN

                spoken = closing
                for token in set(TELEPHONY_TERMINATE_CALL_TOKEN.values()):
                    spoken = spoken.replace(token, "")
                answered = answered or bool(spoken.strip())
                yield TextEmission(closing, raw=True)

            # Post-processing happens AFTER streaming is complete
            messages = [
                *agent_input.history,
                *new_messages
            ]

            stale = await _stale_outcome(is_stale, "before_history_write")
            if stale is not None:
                _turn_outcome = stale
                return
            await (history_writer or update_message_history)(message_history_session_id, messages, **ttl_kw)
            # A turn whose sink caught a failure (voice's trouble line) is saved
            # like any other, as voice saved it, and recorded as the sink says.
            # Chat's sink never reports one: it lets a failure propagate.
            _turn_outcome = sink_outcome or "success"
        except (ReplyBudgetExceeded, _AnswerFailed) as failure:
            # The turn failed before it was answered, or while it was: the agent's
            # tiers all failed, or the budget ran out. The caller is told so in
            # their language, from a fixed line (no model), and the stream ends
            # normally. Still an error.
            _turn_outcome = "error"
            error = failure.__cause__ or failure
            if surface.failure_reply is None:
                raised = True
                turn_error = error
                raise error
            partial = "".join(delivered or ())
            if partial.strip():
                reason = "failed_mid_answer"
            else:
                reason = "budget_exceeded" if isinstance(failure, ReplyBudgetExceeded) else "all_tiers_failed"
                log_context.set_turn_reason(reason)
            # For the turn's ERROR line (_log_turn_end): what the agent raised.
            turn_error = error
            stale = await _stale_outcome(is_stale, "before_failure_reply")
            if stale is not None:
                _turn_outcome = stale
            else:
                failure_text = surface.failure_reply(turn)
                if partial.strip():
                    failure_text = "\n\n" + failure_text
                # Chat's error turn gives its label as the reason; voice keeps it as the route.
                telemetry.record_output(
                    partial + failure_text, f"{reason}: {type(error).__name__}: {error}"[:300]
                )
                delivered = None
        except (GeneratorExit, asyncio.CancelledError):
            raised = True
            # Client hung up: GeneratorExit at a yield, CancelledError when the
            # server cancels the stream mid-await (before the first chunk, say).
            # Re-raised so teardown is normal.
            _turn_outcome = "cancelled"
            raise
        except BaseException as exc:
            raised = True
            _turn_outcome = "error"
            turn_error = exc
            raise
        finally:
            partial = "".join(delivered or ())
            if partial:
                # Stopped mid-answer: what the caller got so far. Voice keeps its
                # spoken chunks itself and takes no "final" output.
                telemetry.record_output(partial, "final")
            try:
                if finalize is not None and not raised:
                    _turn_outcome = await finalize(_turn_outcome) or _turn_outcome
            except asyncio.CancelledError:
                _turn_outcome = "cancelled"
                raise
            except BaseException as exc:
                _turn_outcome = "error"
                turn_error = exc
                raise
            finally:
                _log_turn_end(turn_log, _turn_outcome, answered, turn_error)
                telemetry.record_outcome(_turn_outcome)
                if liveness is not None:
                    await liveness.stop()
                if background is not None:
                    await background.close()
                if prefetched is not None:
                    await _reap_prefetch(prefetched)
        if failure_text is not None:
            # After the turn's outcome is recorded and its liveness stopped.
            yield TextEmission(failure_text)
