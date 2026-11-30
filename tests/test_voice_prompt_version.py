"""
Regression tests for the VOICE_AGENT_PROMPT_VERSION selector and voice's one
system prompt.

The prompt itself is covered exhaustively by tests/test_voice_regressions_apr11_12.py
and tests/test_prompt_behavior.py. This file pins:
  - the env-var dispatch in agents.voice.agent._resolve_voice_prompt_name: "mixed"
    (the prompt's historical name, which prod's voice.yaml sets) and anything else
    resolve to the one prompt
  - that the prompt file exists, loads, and carries the use-case anchors below
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.voice import agent as voice_module
from helpers.utils import get_prompt


PROMPTS_DIR = Path(__file__).resolve().parents[1] / "assets" / "prompts"

VARIANTS = {
    "mixed": "voice_system_translation_pipeline_en",
}

PROFILE_RENDER_CONTEXT = {
    "creation_date_words": "eleventh February two thousand twenty six",
    "service_channels_words": "chat, voice call, and WhatsApp",
    "helpline_number_words": "zero eight zero three five four five three five four five",
}


# ---------------------------------------------------------------------------
# Env-var dispatch
# ---------------------------------------------------------------------------

class TestVoicePromptVersionDispatch:
    @pytest.mark.parametrize(
        "env_value, expected_name",
        [
            (None, "voice_system_translation_pipeline_en"),
            ("", "voice_system_translation_pipeline_en"),
            ("mixed", "voice_system_translation_pipeline_en"),
            ("MIXED", "voice_system_translation_pipeline_en"),
            (" mixed ", "voice_system_translation_pipeline_en"),
        ],
    )
    def test_known_values_resolve(self, monkeypatch, env_value, expected_name):
        if env_value is None:
            monkeypatch.delenv("VOICE_AGENT_PROMPT_VERSION", raising=False)
        else:
            monkeypatch.setenv("VOICE_AGENT_PROMPT_VERSION", env_value)
        assert voice_module._resolve_voice_prompt_name() == expected_name

    def test_unknown_value_falls_back_to_mixed(self, monkeypatch, caplog):
        monkeypatch.setenv("VOICE_AGENT_PROMPT_VERSION", "gpt-7-ultra")
        with caplog.at_level("WARNING"):
            resolved = voice_module._resolve_voice_prompt_name()
        assert resolved == "voice_system_translation_pipeline_en"

    def test_default_constant_is_mixed(self):
        assert voice_module.DEFAULT_VOICE_PROMPT_VERSION == "mixed"

    def test_variant_map_matches_expected(self):
        assert voice_module.VOICE_PROMPT_VARIANTS == VARIANTS


# ---------------------------------------------------------------------------
# The prompt file exists and loads
# ---------------------------------------------------------------------------

class TestAllVariantsLoad:
    @pytest.mark.parametrize("version, filename_stem", list(VARIANTS.items()))
    def test_file_exists(self, version, filename_stem):
        path = PROMPTS_DIR / f"{filename_stem}.md"
        assert path.is_file(), f"Missing prompt file for variant {version}: {path}"

    @pytest.mark.parametrize("version, filename_stem", list(VARIANTS.items()))
    def test_file_loads_via_get_prompt(self, version, filename_stem):
        text = get_prompt(filename_stem, context=PROFILE_RENDER_CONTEXT)
        assert text and len(text.strip()) > 200, f"{version} prompt is empty or too short"


# ---------------------------------------------------------------------------
# Use-case anchors the prompt must keep.
# ---------------------------------------------------------------------------

def _load(version: str) -> str:
    return get_prompt(VARIANTS[version], context=PROFILE_RENDER_CONTEXT)


class TestPromptInvariants:
    @pytest.mark.parametrize("version", list(VARIANTS))
    def test_profile_identity_facts_present(self, version):
        text = _load(version)
        assert f"Creation date: {PROFILE_RENDER_CONTEXT['creation_date_words']}." in text
        assert f"Service channels: {PROFILE_RENDER_CONTEXT['service_channels_words']}." in text
        assert f"Helpline number: {PROFILE_RENDER_CONTEXT['helpline_number_words']}." in text

    @pytest.mark.parametrize("version", list(VARIANTS))
    def test_bonus_tool_routing_and_spoken_rules(self, version):
        text = _load(version)
        lower = text.lower()
        assert "get_farmer_bonus_amount" in text
        assert "bonus" in lower
        # Personal amount vs conceptual distinction
        assert "search_documents" in text
        assert "passbook" in lower or "p d balance" in lower or "pd balance" in lower
        # Voice must not prescribe markdown table output for bonus
        assert "### Bonus Amount" not in text
        assert "| Period | Society | Farmer | Bonus Amount |" not in text

    @pytest.mark.parametrize("version", list(VARIANTS))
    def test_ai_booking_success_names_no_technician(self, version):
        """The Beckn booking result carries only the ticket. Asking for the
        assigned technician invites an invented name."""
        text = _load(version)
        assert "share only the ticket number, never a technician name" in text
        for asked in ("assigned AIT name", "assigned technician's name", "assigned A I technician's name"):
            assert asked not in text

    @pytest.mark.parametrize("version", list(VARIANTS))
    def test_vet_visit_request_is_not_booked(self, version):
        """AMUL-109: health-call booking is gone (#368), but a downer-buffalo
        caller was still offered a vet visit, then sent to the society. With no
        tool to book one, the reply is: can't book, call a vet now, office lookup."""
        text = _load(version)
        assert "No tool books a vet visit" in text or "No tool can book, send, or call a veterinarian" in text
        assert "local veterinarian" in text
        assert "find_nearby_vet_offices" in text
        assert "not the Milk Society" in text or "Do not make the Milk Society the answer" in text
        assert "create_health_call" not in text
