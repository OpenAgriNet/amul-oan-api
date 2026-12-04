"""The seam contract: what a turn receives, what it emits, and the surface it runs.

``app/channels`` models the *delivery medium* (web | whatsapp) — how rendered
text is delivered. This module models the orthogonal axis ``app/channels/base``
reserved: which *pipeline shape* a turn runs (chat or voice). The two compose
rather than nest; see docs/channel-seam-design.md.

Transport-free by construction: nothing here imports FastAPI, Redis, or a
telemetry client, and nothing here may. The transport adapter (``stream_chat_messages``
for chat, ``stream_voice_message`` for voice) builds a ``Turn``, consumes
``Emission`` values, and decides what each one means on its wire.

Following the rule in ``app/channels/base``, a field appears only when something
reads it. The sink and the telemetry are on ``SurfaceProfile`` because ``run_turn``
reads them and chat populates them with its real ones; so are pretranslation
and the agent input.
``Turn.call`` is there because voice's classifiers read it, and the background set
and liveness because ``run_turn`` runs voice's, and the prefetch because it starts
chat's.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Union,
)

from app.channels.base import ChannelProfile

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from pydantic_ai.messages import ModelMessage

    from app.personas import ChatPersona


class Surface(str, Enum):
    #: The text pipeline served from this repo.
    CHAT = "chat"
    #: The telephony pipeline, brought over from voice-oan-api.
    VOICE = "voice"


@dataclass(frozen=True)
class HeatAlertCall:
    """The collar heat alert an outbound call was placed for (app/services/heat_alert_call.py)."""

    event_id: str
    alert_id: str
    animal_no: str
    tag_no: str
    union_code: str = ""
    society_code: str = ""
    farmer_code: str = ""
    #: What Sarlaben already said on this call, word for word, before the farmer's first reply.
    script: str = ""
    #: "cow" or "buffalo" from the farmer's cached animal records; empty when not cached.
    species: str = ""


@dataclass(frozen=True)
class TelephonyCall:
    """The phone call a voice turn belongs to, as the voice adapter found it.

    Established before the turn starts, like the rest of ``Turn``.
    """

    process_id: Optional[str]
    #: This turn is the farmer's reply to the telephony provider's opening
    #: question on an outbound call. The outbound consent gate owns that turn,
    #: so the greeting, identity and fragment short-circuits leave it alone.
    #: The adapter works it out from the outbound stage in Redis.
    outbound_consent_turn: bool = False
    #: The telephony provider the request came from, as it named itself. For the trace.
    provider: Optional[str] = None
    #: ``outbound`` for a call we placed, else ``inbound``. For the trace.
    call_type: str = "inbound"
    #: Set when the call is Sarlaben's heat-alert call: the farmer has just been
    #: asked whether to book an AI visit, and this turn is their answer.
    heat_alert: Optional[HeatAlertCall] = None
    #: The session ownership epoch this request claimed, when the adapter claimed
    #: one. For the trace (turn.v1's ``amul.request_epoch``).
    request_epoch: Optional[int] = None
    #: The trace id the turn opens with, made when the request claimed the session,
    #: and its utterance's (turn.v1's ``amul.utterance_id``). For the trace.
    trace_id: Optional[str] = None
    utterance_id: Optional[str] = None
    #: Set when this request has the words the agent answered on this call a
    #: moment ago, sent again by the provider: that answer, as the caller heard
    #: it, to say again without the agent (app/voice/duplicates.py).
    repeated_answer: Optional[str] = None
    #: Set when this turn only asks to switch the reply language (a static-token
    #: voice caller, app/voice/reply_language.py): the acknowledgement, in the new
    #: language, that is the whole reply. The agent does not run.
    language_switch_ack: Optional[str] = None


@dataclass(frozen=True)
class Turn:
    """Request-invariant input: what the transport established before orchestration.

    It replaces the positional parameter list ``stream_chat_messages`` passes; it
    is not a new product concept.

    Deliberately absent:

    * the request's ``stream`` flag — SSE versus accumulated JSON is a transport
      decision over the same emission stream;
    * a model or resolved pipeline profile — ``llm_core`` resolves the sticky
      pipeline from ``session_id`` inside the turn;
    * a Redis client, a telemetry span, ``FastAPI.BackgroundTasks``, or a mutable
      artifact output list — runtime services are wired where the turn is
      composed, and output leaves only as ``Emission`` values.
    """

    query: str
    session_id: str
    source_lang: str
    target_lang: str
    user_id: str
    #: Verified identity claims (the decoded JWT). Read-only: the adapter hands
    #: over a private copy, so nothing downstream can alter the caller's claims.
    authenticated_user: Mapping[str, Any]
    history: tuple[ModelMessage, ...]
    #: Where this turn's history is persisted. Resolved by the transport; differs
    #: from ``session_id`` when a persona keeps its own conversation.
    history_session_id: str
    persona: ChatPersona
    #: The chat channel's profile. None on voice: a call is not a chat channel,
    #: and nothing voice runs reads one.
    channel: Optional[ChannelProfile] = None
    #: The call a voice turn belongs to. None on chat.
    call: Optional[TelephonyCall] = None
    #: How the farmer entered the question, as the chat client reports it
    #: (amul-telemetry#38). None on voice, and when the client sends none.
    input_method: Optional[str] = None
    #: The trace id the turn's root opens with, made by the chat transport before the
    #: turn so the response can name it (its X-Trace-Id) and a later feedback can
    #: score the turn. None on voice, which keeps its own on the call.
    trace_id: Optional[str] = None
    interactive_milk: bool = False
    milk_context: str = ""


# ── what a turn emits ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class TextEmission:
    """Ordinary caller-visible text, from the model or a deterministic path."""

    text: str
    #: Bypass the surface's output normalizer. Chat has none, so its adapter
    #: ignores this; voice's hangup line ``"Goodbye."`` must skip the Gujarati
    #: allow-list normalizer or it is spoken as ``"."``. The sink's text is raw
    #: too: the sink has already normalized it, and a second pass is not
    #: harmless (voice's "મિલી" became "મિલીલીટરલીટર").
    raw: bool = False


@dataclass(frozen=True)
class AgentActivityEmission:
    """The agent has begun work that fallback must not replay (tool calls).

    On chat this signal is consumed inside ``llm_core``'s first-token walker,
    which is where the commit decision is made, so ``run_turn`` never yields it
    and the chat adapter drops it. It is part of the union so a surface that
    needs the commit point outside ``llm_core`` has a typed place for it rather
    than a sentinel crossing stage boundaries.
    """


@dataclass(frozen=True)
class SideChannelEmission:
    """Caller-visible output delivered OUTSIDE the response stream.

    Voice's telephony nudge is an HTTP POST to a separate endpoint; typed apart
    so it can neither be dropped by a text-only signature nor spoken in-band by
    the TTS batcher. Chat has none.

    It is due while the turn is waiting inside an ``await`` (on the model), where
    a generator cannot hand anything out, so it goes through the
    ``SideChannelSender`` ``run_turn`` is given rather than being yielded.
    """

    text: str


@dataclass(frozen=True)
class ArtifactEmission:
    """The turn's validated private documents (e.g. a Soil Health Card).

    Kept outside model text, translation, TTS, history and trace bodies. One
    emission carries the whole batch because the web client's contract is a
    single terminal frame; see ``app.chat_artifacts``.
    """

    artifacts: tuple[Mapping[str, Any], ...]


Emission = Union[TextEmission, AgentActivityEmission, SideChannelEmission, ArtifactEmission]


# ── runtime services wired where the turn is composed ───────────────────────


class DeferredScheduler(Protocol):
    """Runs work AFTER the turn's response has been delivered.

    "After" is load-bearing: suggestion generation reads the history this turn
    writes, so running it concurrently with the turn would build suggestions
    from the previous turn. The chat adapter backs this with
    ``FastAPI.BackgroundTasks``, which runs once the response has finished.
    """

    def schedule(self, fn: Callable[..., Any], /, *args: Any) -> None: ...


class SideChannelSender(Protocol):
    """Delivers a ``SideChannelEmission`` now, outside the response stream.

    Voice's sends the telephony nudge. Chat has none.
    """

    async def send(self, emission: SideChannelEmission) -> None: ...


class StalenessCheck(Protocol):
    """Whether this request should still speak.

    A call turn goes stale when the caller hangs up or a newer request takes
    over the session; one that keeps talking can speak over the newer one.
    Returns None while the turn should carry on, otherwise the outcome to
    record (voice's are ``cancelled`` and ``stale_request``), and the
    turn stops without emitting or writing anything more. ``reason`` names the
    point that asked, for the logs. Chat has none.
    """

    async def __call__(self, reason: str) -> Optional[str]: ...


# ── the pre-turn classifier chain ───────────────────────────────────────────


@dataclass(frozen=True)
class ClassifierResult:
    """A decision to answer the turn with fixed text instead of the agent's.

    Returned by a pre-turn classifier that MATCHED (one that does not apply
    returns ``None`` and the chain moves on), by the gate before the first
    emission when a background check says the agent's answer must not be sent,
    and by pretranslation or the agent input when they answer instead.
    """

    #: The text to emit to the caller.
    canned_text: str

    #: Names the path in logs and telemetry (e.g. ``"identity"``).
    label: str

    #: Messages to append to the session history, or None to persist nothing.
    #: Chat's identity path persists a (user, assistant) pair; voice's
    #: hold-message path deliberately persists nothing.
    history_pair: Optional[tuple[ModelMessage, ...]] = None

    #: Carried onto the ``TextEmission``; see ``TextEmission.raw``.
    raw: bool = False

    #: How the turn is recorded as having ended. An answer given because a
    #: check failed (chat's fail-closed moderation line) is not a success, and
    #: voice names its own (``outbound_declined``, ``outbound_no_data``).
    outcome: str = "success"

    #: Emitted after ``canned_text`` on its own, raw: voice's hang-up token
    #: after the outbound farewell, which must reach the provider exactly.
    raw_tail: Optional[str] = None


#: Decides, before any background task is spawned or any model is called,
#: whether the turn can be answered outright. Running before the background set
#: is why classifiers never have to cancel anything.
Classifier = Callable[[Turn], Awaitable[Optional[ClassifierResult]]]


# ── the background set and the gate ─────────────────────────────────────────


class TurnBackground(Protocol):
    """One turn's background work, and the gate that consults it.

    Built by ``run_turn`` right after the classifier chain, and building it
    starts the work, so it runs alongside everything up to the agent's first
    chunk. ``run_turn`` pulls that chunk, then asks ``gate``; nothing reaches
    the caller before the answer. ``close`` runs on every exit.
    """

    async def gate(self) -> Optional[ClassifierResult]:
        """None to let the agent's answer through, else what to answer instead."""
        ...

    async def close(self) -> None:
        """Cancel and reap whatever is still running. Never raises."""
        ...


class BackgroundFactory(Protocol):
    """Builds, and so starts, a turn's background work."""

    def __call__(self, turn: Turn, *, execution: Any) -> TurnBackground: ...


# ── liveness ────────────────────────────────────────────────────────────────


class TurnLiveness(Protocol):
    """Keeps a caller who is waiting on the model from hearing only silence.

    Started by ``run_turn`` right after the classifier chain, and stopped just
    before the first thing the caller hears, or when the turn ends without that.
    """

    async def stop(self) -> None:
        """Stop, and reap anything still running. Idempotent; never raises."""
        ...


class LivenessFactory(Protocol):
    """Builds, and so starts, a turn's liveness."""

    def __call__(
        self,
        turn: Turn,
        *,
        started_at: float,
        send: SideChannelSender,
        is_stale: Optional[StalenessCheck],
    ) -> TurnLiveness: ...


# ── prefetch ────────────────────────────────────────────────────────────────


#: A read the agent input needs, started by ``run_turn`` as a task right after
#: the classifier chain, so it runs alongside pretranslation (and chat's
#: moderation) instead of after them. The agent input is handed the task as
#: ``prefetched`` and awaits it where it needs the result; ``run_turn`` cancels
#: it on every exit if it is still running (a declined query, a hang-up).
Prefetch = Callable[[Turn], Coroutine[Any, Any, Any]]


# ── pretranslation ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Pretranslated:
    """The caller's query as the agent will read it."""

    query: str
    #: The language the agent answers in, before any output translation.
    lang: str


class Pretranslation(Protocol):
    """Puts the caller's query into the language the agent reads.

    Returns what the agent is asked, or an answer that ends the turn instead
    (voice asks the caller to repeat when nothing usable came through). It is
    given the turn's background set: voice's must decline a rejected query
    rather than ask for a repeat, and hands the background the English words
    history keeps for the turn. Chat's ignores it.
    """

    async def __call__(
        self,
        turn: Turn,
        *,
        execution: Any,
        background: Optional[TurnBackground],
    ) -> Union[Pretranslated, ClassifierResult]: ...


# ── agent input ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class AgentInput:
    """What the agent is run with for one turn."""

    agent: Any
    #: The caller's message as the agent reads it.
    prompt: str
    #: What the model sees before ``prompt``.
    message_history: list[ModelMessage]
    #: The turn's ``FarmerContext``, handed to pydantic-ai as ``deps`` and to the sink.
    deps: Any
    #: The history the agent's new messages are appended to when the turn is saved.
    history: Sequence[ModelMessage]
    #: Opens the surface's observation around the agent's run, turn.v1's agent
    #: step; the surface writes its output itself, from ``after_run``.
    observe: Callable[[], AbstractContextManager[Any]] = nullcontext
    #: pydantic-ai ``UsageLimits`` for the run, or None for the agent's own.
    usage_limits: Any = None
    #: A limit of the agent's own that the serving tier's output cap never
    #: exceeds (the doctor persona's), or None.
    max_output_ceiling: Optional[int] = None
    #: Given the agent's new messages, a raw line to say after its answer, or
    #: None. Voice's hangs up when the agent said the conversation is closing.
    closing_line: Optional[Callable[[Sequence[ModelMessage]], Optional[str]]] = None
    #: Called with the agent's new messages once its answer has been streamed,
    #: inside ``observe``. Chat's and voice's write the agent's answer on its step;
    #: voice's also records the agent's run.
    after_run: Optional[Callable[[Sequence[ModelMessage]], None]] = None


class AgentInputStep(Protocol):
    """Builds the agent's input from the pretranslated query.

    Returns what the agent is run with, or an answer that ends the turn
    instead: chat's moderation decides here, before the agent starts, and
    declines a query it rejects; voice's outbound consent gate declines or
    reads out milk details. ``translate_to`` is set when the answer will be
    translated for the caller, so the agent answers in English. Voice reads the
    farmer data and the consent verdict off the background set, and asks
    ``is_stale`` before it rewrites history. Chat ignores both. ``prefetched``
    is passed only when the surface sets ``prefetch`` (chat's farmer context),
    so a surface without one need not accept it.
    """

    async def __call__(
        self,
        turn: Turn,
        pretranslated: Pretranslated,
        *,
        execution: Any,
        scheduler: DeferredScheduler,
        translate_to: Optional[str],
        background: Optional[TurnBackground],
        is_stale: Optional[StalenessCheck],
        prefetched: Optional[Awaitable[Any]] = None,
    ) -> Union[AgentInput, ClassifierResult]: ...


# ── the sink ────────────────────────────────────────────────────────────────


class TurnSink(Protocol):
    """One turn's sink: the agent's English token stream in, the caller's text out.

    Chat and voice need different objects here, not two settings of one. Chat
    passes English through or stream-translates it in sentence batches; voice is
    a streaming batcher with its own normalizer and cross-chunk state.
    """

    def stream(self, english: AsyncIterator[str]) -> AsyncIterator[str]:
        """What the caller receives, chunk by chunk."""
        ...

    def final_text(self) -> Optional[str]:
        """The turn's complete output for the trace, or None if nothing was produced."""
        ...

    def outcome(self) -> Optional[str]:
        """How the turn ended, when the sink caught a failure itself and told the
        caller so; None when the answer went through. ``run_turn`` records it in
        place of ``success``; the closing line and the history write still
        happen, as they did on voice."""
        ...


class SinkFactory(Protocol):
    """Builds a turn's sink from what ``run_turn`` knows at that point.

    ``is_stale`` is the turn's staleness check, for a sink that must stop
    speaking mid-answer when the request goes stale (voice's). Chat has none.
    """

    def __call__(
        self,
        turn: Turn,
        *,
        execution: Any,
        deps: Any,
        translate_to: Optional[str],
        is_stale: Optional[StalenessCheck],
    ) -> TurnSink: ...


# ── telemetry ───────────────────────────────────────────────────────────────


class TurnTelemetry(Protocol):
    """One turn's telemetry: the single root span and how the turn went.

    ``run_turn`` owns the lifecycle (one root, opened and closed once, the
    outcome recorded on every exit); the surface owns the contract written
    inside it. Chat writes ``chat.turn.v1``; voice's root, stamps and outcome
    vocabulary are its own.
    """

    def root(self) -> AbstractContextManager[None]:
        """Open the turn's root span for the whole turn, and close it after."""
        ...

    def record_output(self, text: str, label: str) -> None:
        """Record what the caller received. ``label`` names the path: an answer's
        own label, ``"final"`` for the agent's answer, or ``"closing"`` for the
        closing line said after it."""
        ...

    def record_outcome(self, outcome: str) -> None:
        """Record how the turn ended: ``success``, ``cancelled``, ``error``, the
        outcome a ``StalenessCheck`` stopped it with, or one an answer carried."""
        ...


class TelemetryFactory(Protocol):
    """Builds a turn's telemetry from what ``run_turn`` knows before the root opens."""

    def __call__(
        self,
        turn: Turn,
        *,
        pipeline_profile: str,
        pipeline_trace: Any,
    ) -> TurnTelemetry: ...


@dataclass(frozen=True)
class SurfaceProfile:
    """What a surface populates. One field per structure that is built."""

    surface: Surface
    #: Ordered. First match wins and ends the turn. Chat has one; voice has six.
    classifiers: tuple[Classifier, ...] = ()
    #: Turns the agent's English stream into caller text. A surface that always
    #: answers from its classifiers never reaches it, so it may be left unset.
    sink: Optional[SinkFactory] = None
    #: The turn's root span and what is recorded in it. Left unset (as in tests
    #: that build a bare surface), the turn runs without writing a trace.
    telemetry: Optional[TelemetryFactory] = None
    #: Checks that run alongside the turn and gate its first emission. Chat has
    #: none: its moderation decides before the agent starts.
    background: Optional[BackgroundFactory] = None
    #: What the caller hears while the model works. It needs a side channel, so a
    #: turn run without a ``SideChannelSender`` has none. Chat has none.
    liveness: Optional[LivenessFactory] = None
    #: Puts the query into the language the agent reads. Like the sink, a surface
    #: that always answers from its classifiers may leave it unset.
    pretranslation: Optional[Pretranslation] = None
    #: What the agent is run with. Chat's also runs its moderation. Like the
    #: sink, a surface that always answers from its classifiers may leave it unset.
    agent_input: Optional[AgentInputStep] = None
    #: A read the agent input needs, started right after the classifiers so it
    #: runs alongside pretranslation and moderation. Chat's loads the farmer
    #: context. Voice has none: its background set fetches the farmer data.
    prefetch: Optional[Prefetch] = None
    #: Languages switched off for this surface, whose turns are answered in
    #: English. Chat's come from its ``*_CHAT_ENABLED`` settings; voice has none.
    disabled_languages: Optional[Callable[[], set[str]]] = None
    #: What the caller is told when the turn fails before it is answered: the
    #: agent's tiers all failed, or the reply budget ran out. A fixed line in the
    #: turn's language, so it needs no model. Left unset, the failure propagates.
    failure_reply: Optional[Callable[[Turn], str]] = None
    #: Seconds from the start of the turn to the first text the caller gets.
    #: Past it the turn stops waiting and sends ``failure_reply``. A pipeline
    #: file's ``reply_budget_seconds`` setting overrides it; None means no budget.
    reply_budget_seconds: Optional[float] = None
