"""A turn that cannot be answered ends with the surface's failure reply.

28-29 Nov 2026: the agent's Gemma tier timed out and its gpt-5.1 tier was
refused (spend cap), so the stream raised mid-response and web chat showed an
English toast or nothing. Now the farmer gets a fixed line in their language,
the stream ends normally, and the turn is still an error.
"""
import asyncio
import dataclasses
import os
import time
from types import MappingProxyType

import anyio
import pytest

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from app.channels.chat import WEB
from app.services import chat as chat_service
from app.turn import external_writes
from app.turn.external_writes import acts_externally
from app.turn.types import TextEmission, Turn
from tests.test_chat_turn_contract import patch_turn
from tests.test_chat_turn_sequence import _Node


def _turn(lang="gu"):
    return Turn(
        query="How much water?",
        session_id="failure-reply",
        source_lang=lang,
        target_lang=lang,
        user_id="anonymous",
        authenticated_user=MappingProxyType({}),
        history=(),
        history_session_id="failure-reply",
        channel=WEB,
        persona="farmer",
    )


class _Scheduler:
    def schedule(self, fn, /, *args):
        pass


def _outcomes(seen):
    return [
        call.kwargs["value"]
        for call in seen["langfuse"].score_current_trace.call_args_list
        if call.kwargs.get("name") == "turn_outcome"
    ]


class _RefusedRun:
    """Every tier refuses the agent's request, as gpt-5.1 did at its spend cap."""

    async def __aenter__(self):
        raise ConnectionError("connection refused")

    async def __aexit__(self, *_exc):
        return False


class _HangingRun:
    """A model that never sends its first event; records that it was closed."""

    closed = False

    async def __aenter__(self):
        try:
            await asyncio.sleep(3600)
        finally:
            _HangingRun.closed = True

    async def __aexit__(self, *_exc):
        return False


@acts_externally
async def _book_visit():
    await asyncio.sleep(0.12)


async def _look_up_records():
    await asyncio.sleep(0.12)


class _SlowToolRun:
    """28 Nov: the booking tool started at 25 s of voice's 30 s budget and the
    first text came at 31 s. Scaled 1:50: budget 0.6 s, the tool starts at
    0.5 s, the text is ready at 0.62 s."""

    def __init__(self, tool):
        self._tool = tool
        self.ctx = object()
        self.result = type("R", (), {"new_messages": staticmethod(lambda: [])})()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    async def __aiter__(self):
        await asyncio.sleep(0.5)
        await self._tool()
        yield _Node(["Your visit is booked."])


def _counted(monkeypatch):
    """What run_turn's exit counts in turn_outcome_total, as (surface, outcome, reason)."""
    counted = []
    monkeypatch.setattr(
        chat_service.metrics, "record_turn_outcome", lambda *args, **_kw: counted.append(args)
    )
    return counted


def _run(turn, surface):
    async def go():
        emissions = [e async for e in chat_service.run_turn(turn, surface, scheduler=_Scheduler())]
        for _ in range(5):  # let a drain task finish closing the model stream
            await asyncio.sleep(0)
        return emissions

    return asyncio.run(go())


def test_all_tiers_failing_answers_with_the_failure_reply(monkeypatch):
    seen = patch_turn(monkeypatch)
    counted = _counted(monkeypatch)
    monkeypatch.setattr(chat_service.agrinet_agent, "iter", lambda **_kw: _RefusedRun())

    for lang, line in (
        ("gu", chat_service.GENERIC_UNAVAILABLE_MESSAGE_GU),
        ("hi", chat_service.GENERIC_UNAVAILABLE_MESSAGE_HI),
        ("en", chat_service.GENERIC_UNAVAILABLE_MESSAGE_EN),
    ):
        assert _run(_turn(lang), chat_service.CHAT_SURFACE) == [TextEmission(line)]

    assert _outcomes(seen) == ["error", "error", "error"]
    assert counted == [("chat", "error", "all_tiers_failed")] * 3
    assert seen["history_writes"] == []


def test_the_budget_stops_waiting_and_closes_the_model_stream(monkeypatch):
    seen = patch_turn(monkeypatch)
    counted = _counted(monkeypatch)
    _HangingRun.closed = False
    monkeypatch.setattr(chat_service.agrinet_agent, "iter", lambda **_kw: _HangingRun())
    surface = dataclasses.replace(chat_service.CHAT_SURFACE, reply_budget_seconds=0.3)

    started = time.monotonic()
    emissions = _run(_turn("gu"), surface)

    assert time.monotonic() - started < 2
    assert emissions == [TextEmission(chat_service.GENERIC_UNAVAILABLE_MESSAGE_GU)]
    assert _outcomes(seen) == ["error"]
    assert counted == [("chat", "error", "budget_exceeded")]
    assert _HangingRun.closed


def test_a_turn_is_not_cut_once_a_write_tool_has_started(monkeypatch):
    seen = patch_turn(monkeypatch)
    counted = _counted(monkeypatch)
    monkeypatch.setattr(chat_service.agrinet_agent, "iter", lambda **_kw: _SlowToolRun(_book_visit))
    surface = dataclasses.replace(chat_service.CHAT_SURFACE, reply_budget_seconds=0.6)

    emissions = _run(_turn("en"), surface)

    assert chat_service.GENERIC_UNAVAILABLE_MESSAGE_EN not in "".join(e.text for e in emissions)
    assert "booked" in "".join(e.text for e in emissions)
    assert counted == [("chat", "success", "")]


def test_a_read_tool_does_not_lift_the_budget(monkeypatch):
    patch_turn(monkeypatch)
    counted = _counted(monkeypatch)
    monkeypatch.setattr(chat_service.agrinet_agent, "iter", lambda **_kw: _SlowToolRun(_look_up_records))
    surface = dataclasses.replace(chat_service.CHAT_SURFACE, reply_budget_seconds=0.6)

    assert _run(_turn("en"), surface) == [TextEmission(chat_service.GENERIC_UNAVAILABLE_MESSAGE_EN)]
    assert counted == [("chat", "error", "budget_exceeded")]


def test_the_write_tools_are_marked():
    from agents.tools.registry import TOOLS as CHAT_TOOLS
    from agents.voice.tools import TOOLS as VOICE_TOOLS

    def marked(tools):
        return {t.name for t in tools if getattr(t.function, "acts_externally", False)}

    assert marked(CHAT_TOOLS) == {
        "create_ai_call",
        "check_loan_eligibility",
        "initiate_pm_kisan_status_check",
        "check_pm_kisan_status_with_otp",
    }
    assert marked(VOICE_TOOLS) == {"create_ai_call", "check_loan_eligibility"}


def test_a_write_does_not_start_once_the_budget_has_run_out():
    """The deadline fires, then the agent's task reaches a write tool before the
    turn has closed it: the tool must not run, whether the budget's wait is
    still open or has already ended."""
    ran = []

    @acts_externally
    async def book():
        ran.append("booked")

    async def go():
        writes = external_writes.begin_turn()
        with anyio.move_on_after(0) as scope:
            writes.hold(scope)
            try:
                await anyio.sleep(1)
            except BaseException:
                with pytest.raises(asyncio.CancelledError):
                    await book()  # the wait has fired but is still open
                raise
            finally:
                writes.release(scope)
        with pytest.raises(asyncio.CancelledError):
            await book()  # the wait has ended
        return writes

    writes = asyncio.run(go())
    assert ran == []
    assert not writes.started
