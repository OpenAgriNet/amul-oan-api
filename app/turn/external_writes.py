"""Tools that write or act outside the assistant, and the turn's note that one started.

A booking, a loan code issued with its SMS, a PM-KISAN OTP sent: once one of
these has started, run_turn stops its reply budget for the rest of the turn.
A caller told "having trouble, please try again" after a booking may have been
written would book again on the re-call. The turn then waits on the tools' and
models' own timeouts, as it did before the budget existed.
"""
import asyncio
import contextvars
import functools
import inspect
import math
from typing import Any, Callable, Mapping, Optional


class TurnWrites:
    """Whether a write tool has started in this turn. Starting one lifts the
    reply budget's open wait at once, from whichever task runs the tool."""

    def __init__(self) -> None:
        self.started = False
        self._expired = False
        self._scopes: set = set()

    def mark(self) -> bool:
        """Record that a write is starting and lift the budget. False, and
        nothing marked, when the budget has already run out: the turn is
        being cut, so the write must not start."""
        if self._expired or any(scope.cancel_called for scope in self._scopes):
            return False
        self.started = True
        for scope in self._scopes:
            scope.deadline = math.inf
        return True

    def hold(self, scope) -> None:
        """A budget wait (an anyio cancel scope) that a write must lift."""
        self._scopes.add(scope)

    def release(self, scope) -> None:
        self._scopes.discard(scope)
        if scope.cancel_called:
            self._expired = True


_current: contextvars.ContextVar[Optional[TurnWrites]] = contextvars.ContextVar(
    "turn_writes", default=None
)


def begin_turn() -> TurnWrites:
    """Open the turn's record; run_turn calls this before the agent starts, so
    the tasks that run the agent's tools see the same record."""
    writes = TurnWrites()
    _current.set(writes)
    return writes


def acts_externally(
    tool: Optional[Callable[..., Any]] = None,
    *,
    when: Optional[Callable[[Mapping[str, Any]], bool]] = None,
):
    """Mark an async tool as one that writes or acts outside the assistant.

    ``when`` takes the call's arguments and says whether this call does (the
    loan tool only with ``confirmed=true``); without it every call does."""

    def mark(fn: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            writes = _current.get()
            if writes is not None and (
                when is None or when(signature.bind_partial(*args, **kwargs).arguments)
            ):
                if not writes.mark():
                    # Not left to the tool's first await: no write may start.
                    raise asyncio.CancelledError("the turn's reply budget ran out before this write")
            return await fn(*args, **kwargs)

        wrapper.acts_externally = True  # type: ignore[attr-defined]
        return wrapper

    return mark(tool) if tool is not None else mark
