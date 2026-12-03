"""The dev test case API (/api/test-cases/) with a fake Langfuse client. No network."""
import asyncio
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from app.auth.jwt_auth import get_chat_user  # noqa: E402
from app.config import settings  # noqa: E402
from app.routers import test_cases  # noqa: E402
from app.services import test_cases as cases  # noqa: E402

CASE = {
    "source": "chat",
    "submitted_by": "suraj",
    "turns": [{"role": "user", "content": "My buffalo has a swollen leg, call 9876543210, farmer code 1234"}],
}


class NotFound(Exception):
    status_code = 404


class FakeLangfuse:
    def __init__(self):
        self.items = {}
        self.writes = 0
        self.async_api = SimpleNamespace(
            datasets=SimpleNamespace(create=self.create_dataset),
            dataset_items=SimpleNamespace(get=self.get, create=self.create, list=self.list),
        )

    async def create_dataset(self, **_):
        pass

    async def get(self, item_id):
        if item_id not in self.items:
            raise NotFound()
        item = self.items[item_id]
        await asyncio.sleep(0.01)  # the copy comes back over the network, while other requests run
        return item

    async def create(self, *, dataset_name, id, input=None, metadata=None, status=None, expected_output=None):
        self.writes += 1
        at = datetime(2026, 12, 1, tzinfo=timezone.utc) + timedelta(seconds=self.writes)
        old = self.items.get(id, SimpleNamespace(input=None, metadata=None, status="ACTIVE", expected_output=None))
        # Like Langfuse, a field that isn't sent keeps what the item had.
        sent = {"input": input, "metadata": metadata, "status": status, "expected_output": expected_output}
        kept = {key: getattr(old, key) if value is None else value for key, value in sent.items()}
        self.items[id] = SimpleNamespace(id=id, created_at=at, updated_at=at, **kept)

    async def list(self, *, dataset_name, version, page, limit):
        return SimpleNamespace(data=list(self.items.values()), meta=SimpleNamespace(total_pages=1))


class FakeRedis:
    """SET NX and the compare-and-delete script, as the write lock uses them."""

    def __init__(self):
        self.keys = {}

    async def set(self, key, value, ex=None, nx=False):
        if nx and key in self.keys:
            return None
        self.keys[key] = value
        return True

    async def eval(self, script, numkeys, key, token):
        return int(self.keys.get(key) == token and self.keys.pop(key) is not None)


@pytest.fixture
def setup(monkeypatch):
    langfuse = FakeLangfuse()
    monkeypatch.setattr(cases, "get_langfuse_client", lambda: langfuse)
    redis = FakeRedis()
    monkeypatch.setattr(cases, "_redis", lambda: redis)
    monkeypatch.setattr(settings, "test_cases_raw_dataset", "cases")
    monkeypatch.delenv("SCENARIO_GEMMA_BASE_URL", raising=False)
    app = FastAPI()
    app.include_router(test_cases.router, prefix="/api")
    app.dependency_overrides[get_chat_user] = lambda: {"phone": "1"}
    return TestClient(app), langfuse


@pytest.mark.parametrize(
    "body, code",
    [("[1, 2]", 400), ("{not json", 400), ('{"turns": [1], "x": NaN}', 400), ('{"turns": []}', 422), ("{}", 422)],
)
def test_a_bad_body_is_refused(setup, body, code):
    client, langfuse = setup
    sent = client.post("/api/test-cases/", content=body, headers={"Content-Type": "application/json"})
    assert sent.status_code == code and sent.json()["detail"] and not langfuse.items


def test_the_same_case_sent_twice_gets_one_id(setup):
    client, langfuse = setup
    first = client.post("/api/test-cases/", json=CASE)
    again = client.post("/api/test-cases/", json=dict(reversed(list(CASE.items()))))
    assert first.status_code == again.status_code == 202
    assert again.json()["id"] == first.json()["id"] and len(langfuse.items) == 1
    assert langfuse.items[first.json()["id"]].input == CASE


def test_the_list_hides_archived_cases_and_masks_numbers(setup):
    client, langfuse = setup
    kept = client.post("/api/test-cases/", json=CASE).json()["id"]
    gone = SimpleNamespace(id="gone", input={"turns": []}, metadata={}, status="ARCHIVED", created_at=None)
    langfuse.items["gone"] = gone
    listed = client.get("/api/test-cases/")
    assert [case["id"] for case in listed.json()["items"]] == [kept]
    assert "9876543210" not in listed.text and "******3210" in listed.text
    assert "code 1234" not in listed.text and "farmer code [code]" in listed.text


def _listed(client):
    return {case["id"]: case for case in client.get("/api/test-cases/").json()["items"]}


def test_any_tester_edits_a_case_and_hidden_numbers_and_codes_stay(setup):
    client, langfuse = setup
    case = {**CASE, "turns": [*CASE["turns"], {"role": "assistant", "content": "Call 9876543210 with code 1234.",
                                               "original_content": "I can't help.", "trace_id": "t1"}]}
    case_id = client.post("/api/test-cases/", json=case).json()["id"]
    langfuse.items[case_id].metadata["label"] = {"category": "vet"}
    shown = _listed(client)[case_id]
    edit = {
        "by": "yash", "base": shown["updated_at"], "description": "A swollen leg, and who to call.",
        "tags": ["vet"], "turns": [
            {"from": 0, "role": "user", "content": shown["input"]["turns"][0]["content"]},  # as listed
            {"from": 1, "role": "assistant", "content": "Call ******3210 now, code [code]."},  # changed
            {"role": "user", "content": "And the fee?"}, {"role": "assistant", "content": "Rs 100."},
        ],
    }
    assert client.put(f"/api/test-cases/{case_id}/", json=edit).json() == {"id": case_id, "status": "edited"}
    stored = langfuse.items[case_id]
    assert stored.input["turns"][0] == CASE["turns"][0]
    assert stored.input["turns"][1] == {"role": "assistant", "content": "Call 9876543210 now, code 1234.",
                                        "original_content": "I can't help.", "trace_id": "t1"}
    assert stored.input["turns"][2:] == [{"role": "user", "content": "And the fee?"},
                                         {"role": "assistant", "content": "Rs 100."}]
    assert (stored.input["source"], stored.input["submitted_by"], stored.input["tags"]) == ("chat", "suraj", ["vet"])
    assert stored.metadata["label"] == {"category": "vet"} and stored.metadata["received_at"]
    assert [(h["action"], h["by"]) for h in stored.metadata["history"]] == [("edited", "yash")]
    # An edit made on the copy listed before is refused, as are an unknown tester and case.
    assert client.put(f"/api/test-cases/{case_id}/", json=edit).status_code == 409
    assert client.put(f"/api/test-cases/{case_id}/", json={**edit, "by": "someone"}).status_code == 422
    assert client.put("/api/test-cases/nope/", json=edit).status_code == 404


def test_a_mark_that_could_be_two_values_is_refused_where_it_is(setup):
    client, langfuse = setup
    case = {"source": "manual", "submitted_by": "suraj",
            "turns": [{"role": "user", "content": "Farmer code 1111 or farmer code 2222?"},
                      {"role": "assistant", "content": "ok"}]}
    case_id = client.post("/api/test-cases/", json=case).json()["id"]
    shown = _listed(client)[case_id]
    turns = [{"from": n, **{k: t[k] for k in ("role", "content")}} for n, t in enumerate(shown["input"]["turns"])]
    edit = {"by": "suraj", "base": shown["updated_at"], "turns": turns}
    changed = {**edit, "turns": [{**turns[0], "content": turns[0]["content"] + " Which?"}, turns[1]]}
    refused = client.put(f"/api/test-cases/{case_id}/", json=changed)
    assert refused.status_code == 422 and refused.json()["errors"][0]["loc"] == ["turns", 0, "content"]
    assert langfuse.items[case_id].input == case
    # A mark is first read in its own field: this one is the description's 3210, not the turn's.
    langfuse.items[case_id].input["description"] = "Farmer on +91 98765 43210"
    langfuse.items[case_id].input["turns"][1]["content"] = "Call 9876543210"
    shown = _listed(client)[case_id]
    changed = {**edit, "base": shown["updated_at"], "description": shown["input"]["description"] + ", F1"}
    assert client.put(f"/api/test-cases/{case_id}/", json=changed).status_code == 200
    assert langfuse.items[case_id].input["description"] == "Farmer on +91 98765 43210, F1"
    # Left as listed, the turn keeps both codes.
    edit["base"] = cases.stamp(langfuse.items[case_id])
    assert client.put(f"/api/test-cases/{case_id}/", json=edit).status_code == 200
    assert langfuse.items[case_id].input["turns"] == case["turns"]


def test_archive_and_restore_keep_the_case_and_note_who(setup):
    client, langfuse = setup
    case_id = client.post("/api/test-cases/", json=CASE).json()["id"]
    assert client.post(f"/api/test-cases/{case_id}/archive/", json={}).status_code == 422
    assert client.post(f"/api/test-cases/{case_id}/archive/", json={"by": "aayush"}).json()["status"] == "archived"
    assert case_id not in _listed(client)
    edit = {"by": "suraj", "base": cases.stamp(langfuse.items[case_id]), "description": "Changed while archived"}
    assert client.put(f"/api/test-cases/{case_id}/", json=edit).status_code == 409
    assert client.post(f"/api/test-cases/{case_id}/restore/", json={"by": "suraj"}).json()["status"] == "restored"
    stored = langfuse.items[case_id]
    assert case_id in _listed(client) and stored.input == CASE and stored.status == "ACTIVE"
    history = [(h["action"], h["by"]) for h in stored.metadata["history"]]
    assert history == [("archived", "aayush"), ("restored", "suraj")]


def test_two_edits_from_the_same_copy_save_one_and_refuse_the_other(setup):
    client, langfuse = setup
    case_id = client.post("/api/test-cases/", json=CASE).json()["id"]
    base = _listed(client)[case_id]["updated_at"]

    async def both():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app), base_url="http://test") as c:
            return await asyncio.gather(*(c.put(f"/api/test-cases/{case_id}/", json={
                "by": by, "base": base, "description": f"Changed by {by}"}) for by in ("yash", "suraj")))

    assert sorted(r.status_code for r in asyncio.run(both())) == [200, 409]
    assert len(langfuse.items[case_id].metadata["history"]) == 1


def test_a_chat_answer_changed_keeps_what_the_bot_said_and_a_late_label_keeps_the_edit(setup, monkeypatch):
    client, langfuse = setup
    case = {**CASE, "turns": [*CASE["turns"], {"role": "assistant", "content": "Ask your society.", "trace_id": "t1"}]}
    case_id = client.post("/api/test-cases/", json=case).json()["id"]
    turns = [{"from": 0, "role": "user", "content": _listed(client)[case_id]["input"]["turns"][0]["content"]},
             {"from": 1, "role": "assistant", "content": "Rs 100 for a visit."}]
    edit = {"by": "yash", "base": _listed(client)[case_id]["updated_at"], "turns": turns}
    assert client.put(f"/api/test-cases/{case_id}/", json=edit).status_code == 200
    assert langfuse.items[case_id].input["turns"][1] == {"role": "assistant", "content": "Rs 100 for a visit.",
                                                        "original_content": "Ask your society.", "trace_id": "t1"}

    # The label the model gives after the edit joins the case as it is now.
    async def complete(prompt, **_):
        return '{"category": "veterinary_advisory", "answer_type": "answer"}'

    monkeypatch.setattr(cases, "_complete", complete)
    asyncio.run(cases.label_case(langfuse, "cases", case_id, case, {"received_at": "then"}))
    stored = langfuse.items[case_id]
    assert stored.metadata["label"]["category"] == "veterinary_advisory"
    assert [h["action"] for h in stored.metadata["history"]] == ["edited"]
    assert stored.input["turns"][1]["content"] == "Rs 100 for a visit."
