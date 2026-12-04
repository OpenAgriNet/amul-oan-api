"""LLM tier execution policy.

See docs/oss-fallback-design.md. One mechanism, used by every unary pipeline
(pretranslation, moderation, suggestions): a resolved pipeline *variant* becomes
an ordered *attempt chain* — ``[oss, managed]`` for OSS sessions, ``[managed]``
otherwise — and ``execute_with_fallback`` walks it, classifying each failure,
falling back on infrastructure errors, and recording every failure for the
``oss_fallback`` metric.

This module is deliberately inside :mod:`app.llm_core`: application services do
not choose tiers, inspect fallback flags, or implement retry loops.

Core-chat streaming uses ``stream_with_fallback`` (first-token commit): an OSS
failure *before* the first token swaps to managed transparently; once the first
token has reached the caller a swap is impossible, so the error propagates.
The common stream state machine owns both time-to-first-token and commit state.
"""

from __future__ import annotations

import asyncio
import random
import time

import anyio
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cached_property
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

from app.config import settings
from app.llm_core.config_model import (
    AdmissionPolicy,
    PipelineConfig,
    Provider,
    Step,
    StepClientKind,
    Tier,
)
from app.llm_core.factory import build_handle
from app.llm_core import health
from app.llm_core.thinking import ThinkingFilter, strip_thinking_from_messages
from helpers.utils import get_logger

logger = get_logger(__name__)

# Optional Sentry breadcrumbs — best-effort, never a hard dependency.
try:  # pragma: no cover - import guard
    import sentry_sdk as _sentry
except Exception:  # pragma: no cover
    _sentry = None

class FallbackReason(str, Enum):
    """Why an OSS attempt failed. Drives the ``oss_fallback`` rate, sliced by
    pipeline x reason x endpoint — the lever to reduce fallbacks over time."""

    TIMEOUT = "timeout"            # asyncio/HTTP read timeout
    CONNECTION = "connection"      # connect refused / DNS / reset
    HTTP_5XX = "http_5xx"          # vLLM server error
    RATE_LIMITED = "rate_limited"  # 429 / queue full
    OOM = "oom"                    # 5xx whose body marks CUDA OOM
    BAD_OUTPUT = "bad_output"      # schema/validation exhausted (pydantic-ai) — NOT fallbackable
    CANCELLED = "cancelled"        # caller hung up — NOT fallbackable
    UNKNOWN = "unknown"


# We fall back on infrastructure failures only. ``bad_output`` stays on the same
# model (pydantic-ai already retries it; once exhausted it is a model-quality
# problem to fix, not mask) and ``cancelled`` means the caller is gone.
FALLBACKABLE = {
    FallbackReason.TIMEOUT,
    FallbackReason.CONNECTION,
    FallbackReason.HTTP_5XX,
    FallbackReason.RATE_LIMITED,
    FallbackReason.OOM,
    FallbackReason.UNKNOWN,
}

# (G) Breaker evidence — the subset of FALLBACKABLE that genuinely indicts the
# ENDPOINT (the box is down / erroring / overloaded), as distinct from a
# caller-side or context problem. We still fall to the next tier on ANY
# FALLBACKABLE reason, but only feed the health breaker on BREAKER_EVIDENCE — so a
# caller ``TypeError`` (-> UNKNOWN) or a 4xx context-overflow (-> UNKNOWN) can no
# longer trip the OSS breaker and shift everyone to the managed tier. UNKNOWN is
# deliberately excluded; it is fallbackable but is NOT endpoint evidence.
BREAKER_EVIDENCE = {
    FallbackReason.CONNECTION,
    FallbackReason.HTTP_5XX,
    FallbackReason.OOM,
    FallbackReason.RATE_LIMITED,
    FallbackReason.TIMEOUT,
}

_OOM_MARKERS = ("out of memory", "cuda", "oom", "kv cache", "no available memory")


def classify(exc: BaseException) -> FallbackReason:
    """Map an exception raised by an OSS attempt to a FallbackReason.

    Defensive by design: we inspect status codes, attribute and type names, and
    message text rather than importing every provider's exception hierarchy, so
    this keeps working across openai/httpx/aiohttp/pydantic-ai version churn.
    """
    if isinstance(exc, asyncio.CancelledError):
        return FallbackReason.CANCELLED

    name = type(exc).__name__
    msg = str(exc).lower()

    # Timeouts (asyncio.TimeoutError, httpx.ReadTimeout, openai.APITimeoutError, ...)
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)) or "timeout" in name.lower():
        return FallbackReason.TIMEOUT

    # HTTP status carried by openai.APIStatusError / httpx responses / pydantic-ai ModelHTTPError.
    status = getattr(exc, "status_code", None)
    if status is None:
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None) or getattr(resp, "status", None)
    if isinstance(status, int):
        if status == 429:
            return FallbackReason.RATE_LIMITED
        if 500 <= status <= 599:
            if any(m in msg for m in _OOM_MARKERS):
                return FallbackReason.OOM
            return FallbackReason.HTTP_5XX

    # Connection-level failures.
    if isinstance(exc, ConnectionError) or any(
        tok in name.lower() for tok in ("connect", "connection")
    ) or "connection" in msg or "refused" in msg:
        return FallbackReason.CONNECTION

    # pydantic-ai schema/validation exhaustion — explicitly not fallbackable.
    if any(tok in name for tok in ("UnexpectedModelBehavior", "Validation", "Unexpected")):
        return FallbackReason.BAD_OUTPUT

    if any(m in msg for m in _OOM_MARKERS):
        return FallbackReason.OOM

    return FallbackReason.UNKNOWN


@dataclass(frozen=True)
class ExecutionTarget:
    """An inert resolved tier. Its client is built only when the walker reaches it."""

    tier: Tier
    client_kind: StepClientKind
    #: Its place in the step's chain (0 = primary, 1 = first fallback, ...), as the
    #: walker records a served tier; None for a target built outside a chain.
    index: Optional[int] = None

    @cached_property
    def handle(self) -> Any:
        return build_handle(self.tier, self.client_kind)

    @property
    def kind(self) -> str:
        return (
            "oss"
            if self.tier.provider in {Provider.VLLM, Provider.TRANSLATEGEMMA}
            else "managed"
        )

    @property
    def provider(self) -> str:
        return self.tier.provider.value

    @property
    def model_name(self) -> str:
        return self.tier.model

    @property
    def route(self) -> str:
        route = f"{self.provider}:{self.model_name}"
        return f"{route}({self.tier.label})" if self.tier.label else route

    @property
    def served_tier(self) -> Optional[str]:
        """turn.v1's ``amul.served_tier`` for a call this target served: ``route[index]``,
        as llm_core.trace.step_metadata writes the step's; None outside a chain."""
        return f"{self.route}[{self.index}]" if self.index is not None else None

    @property
    def endpoint(self) -> str:
        return self.tier.endpoint or "managed"

    @property
    def timeout(self) -> Optional[float]:
        return self.tier.timeout_ms / 1000.0 if self.tier.timeout_ms is not None else None

    @property
    def ttft(self) -> Optional[float]:
        return self.tier.ttft_ms / 1000.0 if self.tier.ttft_ms is not None else None

    def max_output_tokens(self, default: Optional[int]) -> Optional[int]:
        """The output cap of a call this tier serves: the tier's ``max_output_tokens``,
        else the call site's ``default`` (None: the call sends no cap)."""
        cap = self.tier.max_output_tokens
        return default if cap is None else cap

    def agent_settings(self, ceiling: Optional[int] = None) -> dict[str, Any]:
        """Run kwargs that put this tier's cap on a pydantic-ai agent run, as the
        run's ``max_tokens`` (run settings override the agent's own). Empty when the
        tier sets no cap, so the agent's own ``max_tokens`` applies as before.
        ``ceiling`` is a limit of the caller's own that the cap never exceeds."""
        cap = self.tier.max_output_tokens
        if cap is None:
            return {}
        if ceiling is not None:
            cap = min(cap, ceiling)
        return {"model_settings": {"max_tokens": cap}}

    @property
    def admission(self) -> AdmissionPolicy:
        if self.tier.admission is not AdmissionPolicy.AUTO:
            return self.tier.admission
        if self.tier.provider in {
            Provider.OPENAI,
            Provider.AZURE,
            Provider.ANTHROPIC,
            Provider.GEMINI,
        }:
            return AdmissionPolicy.MANAGED
        return AdmissionPolicy.NONE


@dataclass
class FallbackEvent:
    """Recorded for every classified OSS failure — both fallbacks (``fell_back=True``)
    and non-fallbackable failures (``fell_back=False``), so dashboards see the full
    picture, not just the fallbacks."""

    pipeline: str
    session_id: str
    from_variant: str
    to_variant: Optional[str]
    reason: FallbackReason
    error_class: str
    error_detail: str
    oss_endpoint: str
    oss_model: str
    latency_ms: int
    fell_back: bool
    committed: bool = False
    surface: Optional[str] = None


def emit(event: FallbackEvent) -> None:
    """Record a fallback event.

    Canonical sink is a structured log line (always available, greppable, and the
    source for the ``oss_fallback`` rate metric). Langfuse trace-tagging and a
    Sentry breadcrumb are added best-effort. NOTE: this intentionally does not use
    the canonical telemetry queue — that pipeline is for farmer Q&A analytics, not
    ops metrics; revisit if a fallback event type is added there."""
    reason_value = event.reason.value
    from app import metrics
    metrics.record_fallback(event.pipeline, reason_value, event.fell_back, event.committed, event.surface)

    logger.warning(
        "oss_fallback pipeline=%s reason=%s fell_back=%s from=%s to=%s "
        "endpoint=%s model=%s latency_ms=%s error_class=%s committed=%s session=%s detail=%s",
        event.pipeline,
        event.reason.value,
        event.fell_back,
        event.from_variant,
        event.to_variant,
        event.oss_endpoint,
        event.oss_model,
        event.latency_ms,
        event.error_class,
        event.committed,
        event.session_id,
        event.error_detail,
    )

    if _sentry is not None:
        try:  # pragma: no cover - best effort
            _sentry.add_breadcrumb(
                category="oss_fallback",
                level="warning",
                message=f"{event.pipeline} {event.reason.value} fell_back={event.fell_back}",
                data={
                    "pipeline": event.pipeline,
                    "reason": event.reason.value,
                    "endpoint": event.oss_endpoint,
                    "error_class": event.error_class,
                    "latency_ms": event.latency_ms,
                },
            )
        except Exception:
            pass

    # NOTE: the fallback event lands via the structured log line above + the Sentry
    # breadcrumb. A prior ``client.update_current_trace(...)`` call was removed here:
    # this Langfuse SDK has no ``update_current_trace`` (it always raised and was
    # swallowed, so the tag/metadata never landed). Re-landing fallback-event tags
    # via a supported API (update_current_span) is a tracked follow-up.


def _record_served(
    step: Step,
    target: ExecutionTarget,
    index: int,
    trace_state: Any = None,
) -> None:
    """Tracing-only: thread the tier that actually served (kind + 0-based chain
    index) back to the current turn's pipeline-trace, keyed by the pipeline's
    Step. No-op when no trace context is active; never breaks the request path."""
    try:  # pragma: no cover - best effort
        from app.llm_core import trace as _trace
        _trace.record_served(
            step,
            target.route,
            index,
            trace_state=trace_state,
        )
    except Exception:
        pass


def _record_committed(step: Step, target: ExecutionTarget, trace_state: Any) -> None:
    """Tracing-only, like ``_record_served``: the tier a stream committed to."""
    try:  # pragma: no cover - best effort
        from app.llm_core import trace as _trace
        _trace.record_committed(step, target, trace_state=trace_state)
    except Exception:
        pass


def _record_fell_back(step: Step, trace_state: Any) -> None:
    """Tracing-only, like ``_record_served``: a tier failed before committing."""
    try:  # pragma: no cover - best effort
        from app.llm_core import trace as _trace
        _trace.record_fell_back(step, trace_state=trace_state)
    except Exception:
        pass


# (D) Internal commit sentinel. Agent producers yield this the instant the agent
# does ANY work — the FIRST pydantic-ai model event, which is a tool-call part that
# pydantic-ai emits BEFORE it runs the tools and long before the first TEXT delta.
# ``with_first_token_deadline`` treats the sentinel as the first-token commit, so a
# turn that has begun executing tools can never trip the TTFT deadline and force a
# cross-tier re-run of side-effecting tools (duplicate bookings / SMS) or poison the
# OSS breaker. The sentinel is consumed by the deadline wrapper and is NEVER
# forwarded to the caller. (Liveness is preserved: a truly hung endpoint emits no
# event, so no sentinel arrives and the deadline still fires -> swap.)
class _AgentActivity:
    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debug aid only
        return "<AGENT_ACTIVITY>"


AGENT_ACTIVITY = _AgentActivity()


# (F) Bound concurrent MANAGED-tier admission + honor 429 on the last tier.
# During a full GPU outage ~100% of turns overflow to the managed tier; with no cap
# we drive it into its own 429 with nothing behind it. A per-process semaphore caps
# concurrent managed calls (size from ``MANAGED_MAX_CONCURRENCY``); OSS tiers are
# uncapped. Acquisition is FAIL-OPEN — if a slot can't be had within a short
# timeout we proceed anyway rather than deadlock a farmer's turn.
def _managed_max_concurrency() -> int:
    try:
        return max(1, settings.managed_max_concurrency)
    except Exception:
        return 64


_MANAGED_ACQUIRE_TIMEOUT = 5.0   # fail-open cap on waiting for a managed slot (s)
_RATE_LIMIT_MAX_WAIT = 5.0       # cap on honoring a last-tier 429 Retry-After (s)

# The semaphore is (re)bound to the RUNNING loop lazily: a module-level Semaphore
# binds to whatever loop imported this module and then explodes when awaited from a
# different loop (per-test ``asyncio.run`` loops, a reloaded app loop). Keyed on the
# identity of the running loop, so production creates it exactly once and tests get
# a fresh one per loop.
_managed_sem_state: dict = {"loop": None, "sem": None}


def _get_managed_sem() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    if _managed_sem_state["sem"] is None or _managed_sem_state["loop"] is not loop:
        _managed_sem_state["loop"] = loop
        _managed_sem_state["sem"] = asyncio.Semaphore(_managed_max_concurrency())
    return _managed_sem_state["sem"]


async def _acquire_managed_slot(sem: asyncio.Semaphore) -> bool:
    """Acquire a managed-tier slot; FAIL-OPEN on timeout so a turn never deadlocks.

    Returns True if the slot was acquired (caller must ``release``), False if it
    proceeded uncapped after the acquire timed out."""
    try:
        await asyncio.wait_for(sem.acquire(), _MANAGED_ACQUIRE_TIMEOUT)
        return True
    except asyncio.TimeoutError:
        logger.warning(
            "fallback: managed-tier slot acquire timed out (%.1fs); proceeding uncapped",
            _MANAGED_ACQUIRE_TIMEOUT,
        )
        return False


def _retry_after_seconds(exc: BaseException) -> float:
    """Best-effort ``Retry-After`` (seconds) from a 429, capped + jittered.

    Reads a numeric ``Retry-After`` header off the exception's response when
    present; otherwise a small default backoff. Always bounded by
    ``_RATE_LIMIT_MAX_WAIT`` so a hostile/huge value can't stall the turn."""
    delay: Optional[float] = None
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) or getattr(exc, "headers", None)
    if headers is not None:
        try:
            getter = getattr(headers, "get", None)
            raw = (getter("retry-after") or getter("Retry-After")) if getter else None
            if raw is not None:
                delay = float(str(raw).strip())
        except Exception:
            delay = None
    if delay is None or delay < 0:
        delay = 0.5
    return min(delay, _RATE_LIMIT_MAX_WAIT) + random.uniform(0.0, 0.25)


async def execute_with_fallback(
    *,
    step: Step,
    session_id: str,
    run: Callable[[ExecutionTarget], Awaitable[Any]],
    chain: list[ExecutionTarget],
    trace_state: Any = None,
    surface: Optional[str] = None,
) -> Any:
    """Run ``run(attempt)`` against each tier of the chain, falling back on a
    classified infrastructure failure and recording every failure via ``emit``.

    ``run`` receives the active :class:`ExecutionTarget` and returns the awaitable for that
    tier (e.g. ``agent.run(..., model=attempt.model)``). Returns whatever ``run``
    returns. Re-raises when the failure is non-fallbackable or the chain is
    exhausted, so the caller's existing degrade path (moderation fail-closed,
    pretranslation safe-default, suggestions ``[]``) stays the terminal net.
    """
    pipeline = step.value
    try:
        for i, attempt in enumerate(chain):
            is_last = i == len(chain) - 1
            # (F) Cap concurrent MANAGED-tier admission; OSS tiers stay uncapped.
            sem = _get_managed_sem() if attempt.admission is AdmissionPolicy.MANAGED else None
            retried_rate_limit = False
            while True:
                t0 = time.monotonic()
                acquired = False
                try:
                    if sem is not None:
                        acquired = await _acquire_managed_slot(sem)
                    if attempt.timeout is None:
                        result = await run(attempt)
                    else:
                        with anyio.fail_after(attempt.timeout):
                            result = await run(attempt)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    reason = classify(exc)
                    will_fall_back = reason in FALLBACKABLE and not is_last
                    # (G) FALLBACKABLE decides fall-to-next-tier; only BREAKER_EVIDENCE
                    # (never UNKNOWN) feeds the health breaker, so a caller error / 4xx
                    # overflow can't trip the OSS breaker. Self-gated: a no-op unless
                    # HEALTH_BREAKER_ENABLED, so flag-off behaviour is identical.
                    if reason in BREAKER_EVIDENCE:
                        health.record_failure(attempt.endpoint)
                    emit(
                        FallbackEvent(
                            pipeline=pipeline,
                            surface=surface,
                            session_id=session_id,
                            from_variant=attempt.route,
                            to_variant=chain[i + 1].route if will_fall_back else None,
                            reason=reason,
                            error_class=type(exc).__name__,
                            error_detail=str(exc)[:500],
                            oss_endpoint=attempt.endpoint,
                            oss_model=attempt.model_name,
                            latency_ms=int((time.monotonic() - t0) * 1000),
                            fell_back=will_fall_back,
                        )
                    )
                    # (F) Last tier hit 429 with nothing behind it: ONE bounded retry
                    # honoring Retry-After (capped + jittered) before giving up.
                    if is_last and reason is FallbackReason.RATE_LIMITED and not retried_rate_limit:
                        retried_rate_limit = True
                        await asyncio.sleep(_retry_after_seconds(exc))
                        continue
                    if not will_fall_back:
                        raise
                    break  # fall to the next tier
                else:
                    # Clean success resets the breaker for this endpoint (P2). No-op unless
                    # HEALTH_BREAKER_ENABLED.
                    health.record_success(attempt.endpoint)
                    _record_served(step, attempt, i, trace_state)
                    from app import metrics
                    metrics.record_served(pipeline, attempt.kind, attempt.provider, attempt.model_name, surface)
                    return result
                finally:
                    if acquired:
                        sem.release()
    finally:
        # (Finding #3) Free any half-open probe token granted during chain resolution
        # (``prune_unhealthy`` -> ``is_open``) for EVERY tier in the chain, no matter
        # how the walk ended: a tier that succeeded / failed on any classified reason,
        # a caller cancellation, OR a tier that never executed because an earlier tier
        # returned/raised (a concurrency reorder can move the just-probed tier off
        # index 0). ``release_probe`` is idempotent + self-gated (no-op unless a health
        # flag is on) and only frees the probe slot — it never perturbs the
        # record_success/record_failure breaker transitions above.
        for _tier in chain:
            health.release_probe(_tier.endpoint)


#: Running ``_attempt_events`` drain tasks; see its docstring.
_DRAINS: set[asyncio.Task] = set()


async def _aclose(iterator: Any) -> None:
    """Close an async iterator now, in this task, if it can be closed."""
    aclose = getattr(iterator, "aclose", None)
    if aclose is not None:
        await aclose()


async def _attempt_events(
    attempt: ExecutionTarget,
    source: AsyncIterator[Any],
) -> AsyncIterator[Any]:
    """Drive one attempt in its own task and bound only its first event.

    ``attempt.ttft`` bounds only the wait for the FIRST event; mid-stream gaps
    after it (tool round-trips, slow generation) are NOT bounded — that is why we
    can't just shorten the model's httpx read-timeout, which can't tell a silent
    pre-first-token hang from a normal inter-token gap.

    The agent stream (which carries pydantic-ai's ``run_stream`` anyio cancel
    scope) is driven entirely inside a dedicated task and forwarded chunk-by-chunk
    through a queue; only the first ``queue.get`` is bounded (``asyncio.wait_for``).
    This is deliberate: ``run_stream``'s cancel scope is opened, advanced AND closed
    within that one task, while the consumer only ever awaits a plain queue — so
    THIS generator can be ``aclose()``'d from another task (a client disconnect /
    mid-stream ``GeneratorExit``) without ever touching an anyio scope. An earlier
    version wrapped the stream in an ``anyio.move_on_after`` scope that spanned the
    ``yield``s; that crashed on every disconnect with "exit cancel scope in a
    different task" / "aclose: generator already running". Validated against real
    ``run_stream`` incl. the disconnect path.

    The event is returned unchanged, including ``AGENT_ACTIVITY``. The common
    walker owns commit state and decides whether an event is externally visible.

    The queue is unbounded: it holds at most one answer (a few KB), so the
    model is read at its own speed and its request and pooled connection are
    released when it finishes, not when the slowest caller (a sentence-batch
    translation) has caught up.

    ``_drain`` closes ``source`` itself, in its own task, however it ends.
    ``async for`` does not close the iterator it leaves, and when the queue
    was bounded a cancel usually landed while ``_drain`` waited on
    ``queue.put``, outside ``source``. ``source`` was then left suspended with
    its HTTP response open, for the garbage collector to close in another
    task, which fails inside pydantic-ai (cancel scope and context token
    errors): the response was never closed and its pooled connection stayed
    checked out for the life of the process. ``_DRAINS`` keeps the task
    reachable, so a caller that drops this generator unclosed cannot send
    ``source`` to the collector with it; collecting this generator cancels the
    task, which then closes ``source`` itself.
    """
    queue: asyncio.Queue = asyncio.Queue()
    _CHUNK, _END, _ERR = 0, 1, 2

    async def _drain() -> None:
        items = aiter(source)
        try:
            async for item in items:
                await queue.put((_CHUNK, item))
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # forward pre-/mid-stream failures to the consumer
            await queue.put((_ERR, exc))
            return
        finally:
            await _aclose(items)
        await queue.put((_END, None))

    task = asyncio.create_task(_drain())
    _DRAINS.add(task)
    task.add_done_callback(_DRAINS.discard)
    try:
        deadline = attempt.ttft if attempt.ttft is not None else attempt.timeout
        try:
            if deadline is not None:
                kind, val = await asyncio.wait_for(queue.get(), deadline)
            else:
                kind, val = await queue.get()
        except asyncio.TimeoutError:
            raise TimeoutError(
                f"first-token deadline exceeded ({deadline}s) "
                f"[{attempt.provider}/{attempt.endpoint}]"
            )
        while True:
            if kind == _END:
                return
            if kind == _ERR:
                raise val
            yield val
            kind, val = await queue.get()
    finally:
        # Single-task teardown: cancelling _drain unwinds run_stream's scope in its
        # OWN task (its finally closes ``source`` there). The consumer never
        # entered an anyio scope, so an outer aclose (disconnect) is safe.
        # ``asyncio.wait`` rather than ``await task``: awaiting a task forwards any
        # further cancel of this consumer into it, and an anyio scope cancel (how
        # Starlette ends a streaming response on disconnect) re-cancels every loop
        # step, which would interrupt ``_drain`` closing ``source`` and leak the
        # connection. ``_DRAINS`` keeps the task alive if we stop waiting.
        if not task.done():
            task.cancel()
        await asyncio.wait({task})
        if not task.cancelled():
            task.exception()  # retrieved; _drain forwards real failures via the queue


async def stream_with_fallback(
    *,
    step: Step,
    session_id: str,
    make_stream: Callable[[ExecutionTarget], AsyncIterator[Any]],
    chain: list[ExecutionTarget],
    trace_state: Any = None,
    surface: Optional[str] = None,
) -> AsyncIterator[Any]:
    """Stream a chain tier with *first-token commit* semantics.

    ``make_stream(attempt)`` returns an async iterator of chunks (e.g. English
    text deltas from an agent run on ``attempt.model``). The first yielded chunk
    is the **commit point**:

    * Failure BEFORE the first chunk, on a fallbackable reason and not the last
      tier -> silently swap to the next tier (the client has seen nothing).
    * Failure before the first chunk that is non-fallbackable or on the last tier
      -> re-raise (no tokens sent; caller handles it as today).
    * Failure AFTER the first chunk -> the client already has partial output, so a
      transparent swap is impossible; the exception propagates (no worse than
      today). The per-attempt timeout therefore bounds time-to-first-token only.

    Every classified failure is recorded via ``emit`` (``committed`` distinguishes
    pre- from post-commit).
    """
    pipeline = step.value
    try:
        for i, attempt in enumerate(chain):
            is_last = i == len(chain) - 1
            sem = _get_managed_sem() if attempt.admission is AdmissionPolicy.MANAGED else None
            retried_rate_limit = False
            while True:
                t0 = time.monotonic()
                committed = False
                acquired = False

                try:
                    if sem is not None:
                        acquired = await _acquire_managed_slot(sem)
                    # aclosing: a caller that closes this stream closes the attempt
                    # now, which cancels its drain task and so closes the response.
                    async with aclosing(_attempt_events(attempt, make_stream(attempt))) as events:
                        async for chunk in events:
                            if not committed:
                                _record_committed(step, attempt, trace_state)
                            committed = True
                            if chunk is not AGENT_ACTIVITY:
                                yield chunk
                    # Clean stream finish resets the breaker for this endpoint (P2).
                    health.record_success(attempt.endpoint)
                    _record_served(step, attempt, i, trace_state)
                    from app import metrics
                    metrics.record_served(pipeline, attempt.kind, attempt.provider, attempt.model_name, surface)
                    return  # stream finished cleanly
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    reason = classify(exc)
                    if committed:
                        # Client already received output — a transparent swap is impossible.
                        emit(
                            FallbackEvent(
                                pipeline=pipeline,
                                surface=surface,
                                session_id=session_id,
                                from_variant=attempt.route,
                                to_variant=None,
                                reason=reason,
                                error_class=type(exc).__name__,
                                error_detail=str(exc)[:500],
                                oss_endpoint=attempt.endpoint,
                                oss_model=attempt.model_name,
                                latency_ms=int((time.monotonic() - t0) * 1000),
                                fell_back=False,
                                committed=True,
                            )
                        )
                        raise
                    will_fall_back = reason in FALLBACKABLE and not is_last
                    # (G) Only PRE-commit BREAKER_EVIDENCE feeds the breaker: a post-commit
                    # failure (handled above) is NOT evidence — the box answered and
                    # streamed tokens — and neither is UNKNOWN (a caller/context problem).
                    # Self-gated (no-op unless HEALTH_BREAKER_ENABLED).
                    if reason in BREAKER_EVIDENCE:
                        health.record_failure(attempt.endpoint)
                    emit(
                        FallbackEvent(
                            pipeline=pipeline,
                            surface=surface,
                            session_id=session_id,
                            from_variant=attempt.route,
                            to_variant=chain[i + 1].route if will_fall_back else None,
                            reason=reason,
                            error_class=type(exc).__name__,
                            error_detail=str(exc)[:500],
                            oss_endpoint=attempt.endpoint,
                            oss_model=attempt.model_name,
                            latency_ms=int((time.monotonic() - t0) * 1000),
                            fell_back=will_fall_back,
                            committed=False,
                        )
                    )
                    # (F) Last tier hit 429 pre-commit with nothing behind it: ONE bounded
                    # retry honoring Retry-After. Safe because committed is False (no output
                    # reached the caller), so the retried stream can't duplicate anything.
                    if is_last and reason is FallbackReason.RATE_LIMITED and not retried_rate_limit:
                        retried_rate_limit = True
                        await asyncio.sleep(_retry_after_seconds(exc))
                        continue
                    if will_fall_back:
                        _record_fell_back(step, trace_state)
                        break  # fall to the next tier
                    raise
                finally:
                    if acquired:
                        sem.release()

    finally:
        # (Finding #3) Free any half-open probe token granted during chain
        # resolution (``prune_unhealthy`` -> ``is_open``) for EVERY tier, no matter
        # how the stream ended: a clean finish, any classified pre/post-commit
        # failure, a client disconnect / aclose unwinding through here, OR a tier
        # that never ran because an earlier tier committed/returned (a concurrency
        # reorder can move the just-probed tier off index 0). ``release_probe`` is
        # idempotent + self-gated and only frees the probe slot — it never perturbs
        # the record_success/record_failure breaker transitions above.
        for _tier in chain:
            health.release_probe(_tier.endpoint)


# ── application API ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelInfo:
    provider: str
    model_name: str
    kind: str


@dataclass(frozen=True)
class ExecutionContext:
    """Immutable model config and profile snapshot for one turn/session."""

    session_id: str
    config: PipelineConfig
    profile_name: str
    #: The surface whose config this is ("chat" or "voice").
    surface: str = "chat"
    _trace_state: Any = field(default=None, init=False, repr=False, compare=False)

    @property
    def profile(self):
        return (
            self.config.by_name(self.profile_name)
            or self.config.by_name("managed")
            or self.config.profiles[0]
        )

    @cached_property
    def capabilities(self):
        capabilities = self.profile.capabilities
        if capabilities is None:
            raise ValueError(
                f"profile={self.profile.name} has not been normalized"
            )
        return capabilities

    def _step_plan(self, step: Step):
        plan = self.config.step_plan(self.profile, step)
        if plan is None:
            raise ValueError(
                f"no config for step={step.value} in profile={self.profile_name}"
            )
        return plan

    def _target(
        self, step: Step, tier: Tier, client_kind: Optional[StepClientKind] = None
    ) -> ExecutionTarget:
        from app.llm_core.factory import STEP_CLIENT_KIND, tier_client_kind

        return ExecutionTarget(
            tier, tier_client_kind(client_kind or STEP_CLIENT_KIND[step], tier), index=0
        )

    def target(
        self, step: Step, *, client_kind: Optional[StepClientKind] = None
    ) -> ExecutionTarget:
        """The step's primary tier for this turn's profile. Its client is built
        on first use of ``handle``.

        ``client_kind`` overrides how the tier is built, for a caller that uses a
        step differently from chat: voice runs moderation as a bare
        ``chat.completions`` call, not through a pydantic-ai agent.
        """
        return self._target(step, self._step_plan(step).tiers[0], client_kind)

    def info(self, step: Step) -> ModelInfo:
        target = self._target(step, self._step_plan(step).tiers[0])
        return ModelInfo(target.provider, target.model_name, target.kind)

    def begin_trace(self):
        from app.llm_core import trace

        if self._trace_state is not None:
            return self._trace_state
        current = trace.begin(self.profile_name)
        trace.set_profile(current, self.profile.name, self.profile.weight)
        for step in Step:
            try:
                trace.set_step_primary(
                    current, step, self._target(step, self._step_plan(step).tiers[0])
                )
            except ValueError:
                pass
        object.__setattr__(self, "_trace_state", current)
        return current

    async def _chain(
        self, step: Step, client_kind: Optional[StepClientKind] = None
    ) -> list[ExecutionTarget]:
        from app.llm_core import split

        chain = await split.resolve_chain(
            self.session_id,
            step,
            self.config,
            profile_name=self.profile_name,
            client_kind=client_kind,
        )
        return [replace(target, index=index) for index, target in enumerate(chain)]

    def _record_direct_success(self, step: Step, target: ExecutionTarget) -> None:
        _record_served(step, target, 0, self._trace_state)
        from app import metrics

        metrics.record_served(
            step.value, target.kind, target.provider, target.model_name, self.surface
        )

    async def run_adapter(
        self,
        step: Step,
        invoke: Callable[[ExecutionTarget], Awaitable[Any]],
        *,
        client_kind: Optional[StepClientKind] = None,
    ) -> Any:
        if not self.config.fallback_enabled:
            target = self._target(step, self._step_plan(step).tiers[0], client_kind)
            result = await invoke(target)
            self._record_direct_success(step, target)
            return result
        return await execute_with_fallback(
            step=step,
            session_id=self.session_id[:200],
            run=invoke,
            chain=await self._chain(step, client_kind),
            trace_state=self._trace_state,
            surface=self.surface,
        )

    async def run(self, step: Step, agent: Any, prompt: str, **run_kwargs: Any) -> Any:
        return await self.run_adapter(
            step,
            lambda target: agent.run(
                prompt, model=target.handle, **target.agent_settings(), **run_kwargs
            ),
        )

    async def stream_adapter(
        self,
        step: Step,
        make_stream: Callable[[ExecutionTarget], AsyncIterator[Any]],
    ) -> AsyncIterator[Any]:
        if not self.config.fallback_enabled:
            target = self._target(step, self._step_plan(step).tiers[0])
            committed = False
            chunks = aiter(make_stream(target))
            try:
                async for chunk in chunks:
                    if not committed:
                        committed = True
                        _record_committed(step, target, self._trace_state)
                    if chunk is not AGENT_ACTIVITY:
                        yield chunk
            finally:
                await _aclose(chunks)
            self._record_direct_success(step, target)
            return
        async with aclosing(stream_with_fallback(
            step=step,
            session_id=self.session_id[:200],
            make_stream=make_stream,
            chain=await self._chain(step),
            trace_state=self._trace_state,
            surface=self.surface,
        )) as chunks:
            async for chunk in chunks:
                yield chunk

    async def stream(
        self,
        agent: Any,
        prompt: str,
        *,
        message_history: list,
        deps: Any,
        new_messages: list,
        usage_limits: Any = None,
        max_output_ceiling: Optional[int] = None,
    ) -> AsyncIterator[str]:
        """Stream Agent text, committing on its first model activity event.

        Gemma's thinking markers are taken out of the text, as it streams and
        as it is saved to the history (#612). Each attempt runs with its own
        tier's output cap (``max_output_ceiling`` bounds it: the doctor
        persona's limit)."""

        async def raw(tier: ExecutionTarget) -> AsyncIterator[Any]:
            activity_signaled = False
            staged_ui = [ui for name in ("_milk_ui", "_booking_ui", "_selector_ui") if (ui := getattr(deps, name, None)) is not None]
            for ui in staged_ui:
                ui.request = None
            completed = False
            try:
                async with agent.iter(
                    user_prompt=prompt,
                    message_history=message_history,
                    deps=deps,
                    usage_limits=usage_limits,
                    model=tier.handle,
                    **tier.agent_settings(max_output_ceiling),
                ) as agent_run:
                    async for node in agent_run:
                        if type(node).__name__ != "ModelRequestNode":
                            continue
                        # One model response: a block it leaves open ends with it.
                        thinking = ThinkingFilter()
                        async with node.stream(agent_run.ctx) as request_stream:
                            async for event in request_stream:
                                if not activity_signaled:
                                    activity_signaled = True
                                    yield AGENT_ACTIVITY
                                event_type = type(event).__name__
                                text = None
                                if event_type == "PartStartEvent" and type(event.part).__name__ == "TextPart":
                                    text = event.part.content
                                elif event_type == "PartDeltaEvent" and type(event.delta).__name__ == "TextPartDelta":
                                    text = event.delta.content_delta
                                if text:
                                    text = thinking.feed(text)
                                    if text:
                                        yield text
                        rest = thinking.flush()
                        if rest:
                            yield rest
                    result_messages = agent_run.result.new_messages()
                    strip_thinking_from_messages(result_messages)
                    new_messages.extend(result_messages)
                completed = True
            finally:
                if not completed:
                    for ui in staged_ui:
                        ui.request = None

        async with aclosing(self.stream_adapter(Step.AGENT, raw)) as chunks:
            async for chunk in chunks:
                yield chunk


async def context(session_id: str, surface: str = "chat") -> ExecutionContext:
    """Snapshot the surface's current config and resolve the session profile exactly once."""
    from app.llm_core import runtime, split

    config = runtime.get_pipeline(surface)
    profile_name = await split.resolve_profile(session_id, config)
    return ExecutionContext(
        session_id=session_id, config=config, profile_name=profile_name, surface=surface
    )
