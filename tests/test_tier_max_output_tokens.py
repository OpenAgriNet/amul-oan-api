"""A tier's max_output_tokens is the output cap of every call it serves.

Each request is caught where the OpenAI SDK would send it: its cap is recorded and
the request fails with a connection error, so the step falls back through every
tier and each attempt shows the cap it was sent with."""
import asyncio

import httpx
import openai
import pytest
from openai.resources.chat.completions import AsyncCompletions
from pydantic import ValidationError

from agents.agrinet import agrinet_agent
from agents.deps import FarmerContext
from agents.doctor import doctor_agent
from agents.suggestions import suggestions_agent
from app.config import settings
from app.llm_core.config_model import NamedProfile, PipelineConfig, Step, StepClientKind, StepConfig, Tier
from app.llm_core.execution import ExecutionContext
from app.services import translation as tr
from app.voice import moderation as vmod
from app.voice import non_meaningful as nm
from app.voice import outbound_consent as oc
from app.voice import pretranslation as vpre

GEMMA = "http://gemma.test/v1"


@pytest.fixture
def sent(monkeypatch):
    """The cap each request carried, in order: (model, {cap kwarg: value})."""
    monkeypatch.setenv("TEST_LLM_KEY", "test")
    monkeypatch.setattr(settings, "health_breaker_enabled", False)
    monkeypatch.setattr(settings, "health_poller_enabled", False)
    for module in (tr, vpre, vmod, nm, oc):
        monkeypatch.setattr(module, "_get_langfuse", lambda: None)
    seen = []

    async def create(self, *args, **kwargs):
        caps = {
            k: v for k, v in kwargs.items()
            if k in ("max_tokens", "max_completion_tokens")
            and not isinstance(v, (openai.NotGiven, openai.Omit))
        }
        seen.append((kwargs["model"], caps))
        raise openai.APIConnectionError(request=httpx.Request("POST", str(self._client.base_url)))

    monkeypatch.setattr(AsyncCompletions, "create", create)
    return seen


def _tier(provider, model, cap=None, **kw):
    endpoint = GEMMA if provider == "vllm" else None
    return Tier(provider=provider, model=model, endpoint=endpoint, api_key_env="TEST_LLM_KEY",
                max_output_tokens=cap, **kw)


def _execution(steps, surface="chat"):
    config = PipelineConfig(
        profiles=[NamedProfile(name="oss", weight=100, steps={
            step: StepConfig(tiers=tiers) for step, tiers in steps.items()
        })],
        fallback_enabled=True,
    )
    return ExecutionContext(session_id="caps", config=config, profile_name="oss", surface=surface)


def _gemma_then_gpt(gemma_cap, gpt_cap, **kw):
    return [_tier("vllm", "gemma", gemma_cap, **kw), _tier("openai", "gpt", gpt_cap)]


async def _drain(agen):
    with pytest.raises(Exception):
        async for _ in agen:
            pass


def _stream_agent(agent, execution, **kw):
    async def go():
        with agent.override(tools=[], instructions="test"):
            await _drain(execution.stream(
                agent, "q", message_history=[], deps=FarmerContext(query="q"), new_messages=[], **kw
            ))
    asyncio.run(go())


# ── the field ────────────────────────────────────────────────────────────────


def test_max_output_tokens_is_optional_and_a_positive_int():
    assert _tier("vllm", "gemma").max_output_tokens is None
    assert _tier("vllm", "gemma", 512).max_output_tokens == 512
    for bad in (0, -1, "512", True, 1.5):
        with pytest.raises(ValidationError):
            _tier("vllm", "gemma", bad)


# ── agents (pydantic-ai) ─────────────────────────────────────────────────────


def test_agent_attempts_each_send_their_own_tiers_cap(sent):
    """The managed fallback is sent the managed tier's cap, not the Gemma tier's."""
    _stream_agent(agrinet_agent, _execution({Step.AGENT: _gemma_then_gpt(111, 222)}))
    assert sent == [("gemma", {"max_completion_tokens": 111}), ("gpt", {"max_completion_tokens": 222})]


def test_agent_without_tier_caps_sends_its_own_default(sent):
    _stream_agent(agrinet_agent, _execution({Step.AGENT: _gemma_then_gpt(None, None)}))
    assert sent == [("gemma", {"max_completion_tokens": 4000}), ("gpt", {"max_completion_tokens": 4000})]


def test_a_tier_cap_above_the_agents_default_wins(sent):
    _stream_agent(agrinet_agent, _execution({Step.AGENT: _gemma_then_gpt(8000, None)}))
    assert sent == [("gemma", {"max_completion_tokens": 8000}), ("gpt", {"max_completion_tokens": 4000})]


def test_the_doctor_keeps_its_own_limit_under_the_tier_cap(sent):
    execution = _execution({Step.AGENT: _gemma_then_gpt(4000, 800)})
    _stream_agent(doctor_agent, execution, max_output_ceiling=1200)
    assert sent == [("gemma", {"max_completion_tokens": 1200}), ("gpt", {"max_completion_tokens": 800})]


def test_unary_agent_steps_send_the_tier_cap_and_none_when_unset(sent):
    """Suggestions send no cap of their own: none stays none."""
    for caps in ((None, None), (333, 444)):
        execution = _execution({Step.SUGGESTIONS: _gemma_then_gpt(*caps)})
        with suggestions_agent.override(instructions="test"), pytest.raises(Exception):
            asyncio.run(execution.run(Step.SUGGESTIONS, suggestions_agent, "q"))
    assert [c for _, c in sent] == [{}, {}, {"max_completion_tokens": 333}, {"max_completion_tokens": 444}]


# ── raw clients ──────────────────────────────────────────────────────────────


def test_chat_pretranslation_sends_each_tiers_cap(sent):
    for caps in ((None, None), (111, 222)):
        execution = _execution({Step.PRE_TRANSLATION: _gemma_then_gpt(*caps)})
        with pytest.raises(Exception):
            asyncio.run(execution.run_adapter(
                Step.PRE_TRANSLATION,
                lambda tier: tr.pretranslate_with_tier(tier, text="પાણી", source_lang="gu"),
            ))
    assert [c["max_completion_tokens"] for _, c in sent] == [512, 512, 111, 222]


def test_voice_moderation_and_pretranslation_send_each_tiers_cap(sent):
    for caps in ((None, None), (111, 222)):
        execution = _execution({
            Step.MODERATION: _gemma_then_gpt(*caps),
            Step.PRE_TRANSLATION: _gemma_then_gpt(*caps),
        }, surface="voice")
        asyncio.run(vmod.check_moderation("પાણી", "gu", execution=execution))
        with pytest.raises(Exception):
            asyncio.run(execution.run_adapter(
                Step.PRE_TRANSLATION,
                lambda a: vpre._pretranslate_on(
                    a, text="પાણી", source_lang="gu", conversation=[], pipeline_profile="oss"
                ),
                client_kind=StepClientKind.RAW_OPENAI,
            ))
    assert [c["max_completion_tokens"] for _, c in sent] == [200, 200, 1024, 1024, 111, 222, 111, 222]


def test_the_consent_check_keeps_its_own_limit_under_the_classifier_tiers_cap(sent):
    for cap in (None, 120, 50):
        execution = _execution({Step.NON_MEANINGFUL: [_tier("vllm", "gemma", cap)]}, surface="voice")
        asyncio.run(nm.check_non_meaningful_streak(["hmm"] * 5, "gu", execution=execution))
        asyncio.run(oc.classify_consent("હા", "gu", execution=execution))
    assert [c["max_completion_tokens"] for _, c in sent] == [120, 80, 120, 80, 50, 50]


def test_post_translation_cap_per_tier(sent):
    """A script-only tier's cap still scales with the source; the tier's
    max_output_tokens takes the place of its 4096 ceiling."""
    long = "Keep the shed dry. " * 200
    for caps in ((None, None), (3000, 1500)):
        execution = _execution({Step.POST_TRANSLATION: _gemma_then_gpt(*caps, target_script_only=True)})
        for text in ("Keep the calf warm.", long):
            with pytest.raises(Exception):
                asyncio.run(tr.translate_text(text, "english", "gujarati", execution=execution))
    short_cap = 2 * len("Keep the calf warm.") + 64
    assert [c["max_completion_tokens"] for _, c in sent] == [
        short_cap, 2048, 4096, 2048,
        short_cap, 1500, 3000, 1500,
    ]
