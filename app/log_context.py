"""Request and turn identifiers carried on every log line and outbound call.

Middleware sets the request id (from ``X-Request-ID``, else a fresh one) when a
request starts; ``run_turn`` opens a ``TurnState`` with the session, turn and
surface. The JSON log formatter reads both, so a WARNING/ERROR line names its
turn without each call site passing ids. ``outbound_headers()`` gives the same
ids to the HTTP calls a turn makes.

The turn state is a mutable object held in a context variable: a task the turn
spawns copies the context, so it shares the same object, and a reason set there
(``set_turn_reason``) is seen by ``run_turn``'s exit.
"""

from __future__ import annotations

import contextvars
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

_request_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("request_id", default=None)
# The ASGI scope: the router puts the matched route on it during the request.
_scope: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("scope", default=None)
_request_started: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar(
    "request_started", default=None
)

# A client-sent id is echoed into logs and onward headers, so only a plain token.
_SAFE_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")


@dataclass
class TurnState:
    surface: str
    session_id: Optional[str]
    turn_id: str
    trace_id: Optional[str] = None
    started: float = field(default_factory=time.perf_counter)
    #: Why the turn failed, set by the path that knows (e.g. all_tiers_failed).
    #: run_turn's exit records it instead of success/empty_answer.
    reason: str = ""


_turn: contextvars.ContextVar[Optional[TurnState]] = contextvars.ContextVar("turn", default=None)


def new_id() -> str:
    return uuid.uuid4().hex


def start_request(header_value: Optional[str], scope: Optional[dict] = None) -> str:
    """Bind this request's id (the caller's ``X-Request-ID`` when it is a plain
    token, else a new one) and return it. Clears any turn left in the context."""
    rid = header_value if header_value and _SAFE_ID.fullmatch(header_value) else new_id()
    _request_id.set(rid)
    _scope.set(scope)
    _request_started.set(time.perf_counter())
    _turn.set(None)
    return rid


def begin_turn(
    surface: str, session_id: Optional[str], turn_id: Optional[str] = None, trace_id: Optional[str] = None
) -> TurnState:
    """Open the turn's state; ``run_turn`` calls this once per turn."""
    state = TurnState(surface=surface, session_id=session_id, turn_id=turn_id or new_id(), trace_id=trace_id)
    _turn.set(state)
    return state


def current_turn() -> Optional[TurnState]:
    return _turn.get()


def set_turn_reason(reason: str) -> None:
    """Mark the current turn as failed for ``reason`` (one of the fixed reasons
    in ``app.metrics.record_turn_outcome``). run_turn's exit then counts the turn
    as outcome=error with this reason and logs it, instead of success. A no-op
    outside a turn."""
    state = _turn.get()
    if state is not None:
        state.reason = reason


def _route() -> Optional[str]:
    scope = _scope.get()
    if scope is None:
        return None
    return getattr(scope.get("route"), "path", None)


def request_id() -> Optional[str]:
    return _request_id.get()


def snapshot() -> dict:
    """The ids known here, for the log formatter (None when unknown)."""
    state = _turn.get()
    started = state.started if state is not None else _request_started.get()
    return {
        "request_id": _request_id.get(),
        "session_id": state.session_id if state else None,
        "turn_id": state.turn_id if state else None,
        "trace_id": state.trace_id if state else None,
        "surface": state.surface if state else None,
        "route": _route(),
        "elapsed_ms": int((time.perf_counter() - started) * 1000) if started is not None else None,
    }


def outbound_headers() -> dict[str, str]:
    """``X-Request-ID`` (+ ``X-Turn-ID`` / ``X-Session-ID`` inside a turn) for an
    outbound HTTP call. Empty outside a request."""
    state = _turn.get()
    candidates = {
        "X-Request-ID": _request_id.get(),
        "X-Turn-ID": state.turn_id if state is not None else None,
        "X-Session-ID": state.session_id if state is not None else None,
    }
    # The session id is the client's: a value that is not a plain token (spaces,
    # newlines, non-ASCII) would make httpx refuse the whole call, so it is left off.
    return {k: str(v) for k, v in candidates.items() if v and _SAFE_ID.fullmatch(str(v))}


async def httpx_request_hook(request) -> None:
    """httpx ``event_hooks={"request": [...]}`` hook: stamp the ids on the call,
    keeping any the caller set itself. Never raises: an id header must not
    fail the call it rides on."""
    try:
        for key, value in outbound_headers().items():
            if key not in request.headers:
                request.headers[key] = value
    except Exception:
        pass
