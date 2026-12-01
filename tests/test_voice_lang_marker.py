"""The static-token voice contract: 401 without the token, the <lang:CODE>
marker first, plain text cut on whitespace, and the reply language read from
the caller's words and kept per call."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import settings
from app.routers import voice as voice_router
from app.voice import reply_language
from tests.test_voice_route import no_heat_alert, no_kept_answers, world  # noqa: F401 (fixtures)

TOKEN = "static-test-token"


@pytest.mark.parametrize(
    "text, kept, expected",
    [
        ("How many animals do I have", None, "en"),
        ("મારી પાસે કેટલા પશુ છે", "en", "gu"),
        ("ನನ್ನ ಬಳಿ ಎಷ್ಟು ಪ್ರಾಣಿಗಳಿವೆ", "gu", "kn"),
        ("मेरे पास कितने पशु हैं", "gu", "hi"),
        ("माझ्याकडे किती जनावरे आहेत", "hi", "mr"),
        ("હિન્દીમાં બોલો", "gu", "hi"),  # asked for, in Gujarati script
        ("मराठीत बोला", "hi", "mr"),
        ("please speak in Kannada", "gu", "kn"),
        ("मुझे गुजराती नहीं आती", "gu", "hi"),  # a negated name is not a request
        ("गाय दूध", "mr", "mr"),  # Devanagari with no telling words keeps Marathi
        ("ok", "hi", "hi"),  # too little to tell: the call's language stands
        ("5", None, "gu"),  # nothing kept: the source_lang sent
        ("আমার কটা গরু আছে", "gu", "bn"),
        ("ਮੇਰੇ ਕੋਲ ਕਿੰਨੇ ਪਸ਼ੂ ਹਨ", "gu", "pa"),
        # An explicit request wins over the words' language and script.
        ("I want to speak in Hindi", "gu", "hi"),
        ("Hindi mein baat karo", "gu", "hi"),
        ("mujhe gujrati mein jawab do", "hi", "gu"),
        ("হিন্দিতে কথা বলুন", "bn", "hi"),
        ("I don't understand Gujarati, speak in Hindi", "gu", "hi"),
        ("हिंदी नहीं आती, गुजराती में बोलो", "hi", "gu"),
        # Romanized Hindi, Gujarati and Marathi are those languages, not English.
        ("mujhe gaay ke baare mein batao", "gu", "hi"),
        ("maari bhens dudh nathi aapti", "hi", "gu"),
        ("majhya gaila taap aahe", "gu", "mr"),
        ("haan", "gu", "gu"),
    ],
)
def test_the_fallback_reply_language(text, kept, expected):
    assert reply_language.decide(text, kept, "gu").code == expected


@pytest.fixture
def static_client(world, monkeypatch):  # noqa: F811
    store = {}

    class _Redis:
        async def get(self, key):
            return store.get(key)

        async def set(self, key, value, ex=None):
            store[key] = value

    async def _no_farmer(*_a, **_kw):
        return None

    from agents.voice import agent as voice_agents
    from app.voice import agent_input as ai
    from app.voice import background as bg

    # The listed caller is signed in: the signed-in agent answers, with no farmer data.
    monkeypatch.setattr(voice_agents.voice_agent_signed_in, "iter", voice_agents.voice_agent.iter)
    monkeypatch.setattr(bg, "get_or_fetch_farmer_data", _no_farmer)
    monkeypatch.setattr(ai, "get_farmer_data_cached_only", _no_farmer)
    monkeypatch.setattr(ai, "enqueue_farmer_refresh", _no_farmer)
    monkeypatch.setattr(reply_language, "redis_client", _Redis())
    model = {"code": None}  # what the identification answers; None = it failed

    async def _identify(*_a):
        return model["code"]

    monkeypatch.setattr(reply_language, "identify", _identify)
    monkeypatch.setattr(settings, "voice_static_bearer_token", TOKEN)
    monkeypatch.setattr(settings, "voice_static_token_callers", "5550000001")
    app = FastAPI()
    app.include_router(voice_router.router)
    client = TestClient(app)

    def ask(query, token=TOKEN, user_id="5550000001", lang="gu"):
        params = {"session_id": "call-1", "query": query, "source_lang": lang, "target_lang": lang, "user_id": user_id}
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return client.get("/voice/", params=params, headers=headers)

    ask.model = model
    return ask


def test_a_missing_or_wrong_token_is_401_and_another_caller_403(static_client):
    assert static_client("How many animals do I have", token=None).status_code == 401
    assert static_client("How many animals do I have", token="wrong").status_code == 401
    assert static_client("How many animals do I have", user_id="9990001112").status_code == 403


def test_the_marker_comes_first_and_stays_out_of_history(static_client, world):  # noqa: F811
    response = static_client("How many animals do I have", lang="gu")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == "<lang:en> Give her water."
    ((_, messages),) = world["history_writes"]
    assert "<lang:" not in repr(messages)


def test_the_language_is_kept_for_a_turn_that_does_not_tell(static_client):
    assert static_client("please answer in English from now").text.startswith("<lang:en> ")
    assert static_client("ok").text.startswith("<lang:en> ")


def test_the_model_names_the_language_and_a_failed_call_falls_back(static_client):
    static_client.model["code"] = "pa"
    assert static_client("How many animals do I have").text.startswith("<lang:pa> ")
    static_client.model["code"] = None  # failed: the words decide, as English
    assert static_client("How many animals do I have").text.startswith("<lang:en> ")


@pytest.mark.parametrize("raw, code", [("hi", "hi"), (" Mr.\n", "mr"), ("bn", "bn"), ("none", None), ("", None)])
def test_a_code_is_read_from_the_model_text(raw, code):
    assert reply_language.parse_code(raw) == code


def test_chunks_end_on_whitespace():
    from app.services.voice import _on_whitespace

    sent, held = _on_whitespace(("Gi",), "", raw=False)
    assert (sent, held) == ((), "Gi")
    sent, held = _on_whitespace(("ve her water. Dri",), held, raw=False)
    assert (sent, held) == (("Give her water. ",), "Dri")
    assert _on_whitespace(("<END>",), held, raw=True) == (("Dri", "<END>"), "")


@pytest.mark.parametrize("first, second", [("हैं।", "कृपया"), ("करा.", "जर"), ("হয়।", "যদি"), ("ਹੈ।", "ਕਿਰਪਾ")])
def test_a_translated_sentence_after_a_full_stop_starts_with_a_space(first, second):
    from types import SimpleNamespace

    from app.voice.sink import VoiceSink

    sink = SimpleNamespace(_last_emitted_sig_char=None)
    assert VoiceSink._prepare_translated_emit(sink, first) == first
    assert VoiceSink._prepare_translated_emit(sink, second) == " " + second


@pytest.mark.parametrize("target, switches, line", [("gu", True, True), ("en", True, True), ("gu", False, False), ("hi", False, True)])
def test_a_switching_caller_is_never_told_english_only(target, switches, line):
    from agents.deps import FarmerContext
    from app.voice.agent_input import _build_query_hints_request, _runtime_context_message

    deps = FarmerContext(query="q", target_lang=target, reply_language_switches=switches)
    hints = _build_query_hints_request(deps).parts[0].content
    assert ("Never say you can only answer in English" in hints) is line
    assert ("translates" in hints) is (line and target != "en")
    # Not in the stable context, so a switch does not break the cached prefix.
    assert "Reply language" not in _runtime_context_message(deps)
