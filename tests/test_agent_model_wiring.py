"""Agent definitions are behavior-only; llm_core owns executable models."""

from agents.agrinet import agrinet_agent
from agents.moderation import moderation_agent
from agents.suggestions import suggestions_agent


def test_agents_have_no_construction_time_model():
    """A missing per-turn resolver result must fail, not use a hidden singleton."""
    assert agrinet_agent.model is None
    assert moderation_agent.model is None
    assert suggestions_agent.model is None
