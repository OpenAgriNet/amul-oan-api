"""The dev test case API (/api/test-cases/) with a fake Langfuse client. No network."""
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from app.auth.tester_auth import get_tester  # noqa: E402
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
        return self.items[item_id]

    async def create(self, *, dataset_name, id, input=None, metadata=None, status="ACTIVE", expected_output=None):
        self.writes += 1
        at = datetime(2026, 12, 1, tzinfo=timezone.utc) + timedelta(seconds=self.writes)
        self.items[id] = SimpleNamespace(id=id, input=input, metadata=metadata, status=status, created_at=at,
                                         updated_at=at, expected_output=expected_output)

    async def list(self, *, dataset_name, version, page, limit):
        return SimpleNamespace(data=list(self.items.values()), meta=SimpleNamespace(total_pages=1))


@pytest.fixture
def setup(monkeypatch):
    langfuse = FakeLangfuse()
    monkeypatch.setattr(cases, "get_langfuse_client", lambda: langfuse)
    monkeypatch.setattr(settings, "test_cases_raw_dataset", "cases")
    monkeypatch.delenv("SCENARIO_GEMMA_BASE_URL", raising=False)
    app = FastAPI()
    app.include_router(test_cases.router, prefix="/api")
    client = TestClient(app)
    sign_in(client, "suraj")
    return client, langfuse


def sign_in(client, tester):
    client.app.dependency_overrides[get_tester] = lambda: {"sub": f"kc-{tester}", "id": tester}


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
    # A case is put down to the tester signed in, whatever it says.
    sign_in(client, "yash")
    other = client.post("/api/test-cases/", json=CASE).json()["id"]
    assert other != first.json()["id"] and langfuse.items[other].input["submitted_by"] == "yash"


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
    sign_in(client, "yash")
    edit = {
        "base": shown["updated_at"], "description": "A swollen leg, and who to call.",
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
    # An edit made on the copy listed before is refused, as is an unknown case.
    assert client.put(f"/api/test-cases/{case_id}/", json=edit).status_code == 409
    assert client.put("/api/test-cases/nope/", json=edit).status_code == 404


def test_a_mark_that_could_be_two_values_is_refused_where_it_is(setup):
    client, langfuse = setup
    case = {"source": "manual", "submitted_by": "suraj",
            "turns": [{"role": "user", "content": "Farmer code 1111 or farmer code 2222?"},
                      {"role": "assistant", "content": "ok"}]}
    case_id = client.post("/api/test-cases/", json=case).json()["id"]
    shown = _listed(client)[case_id]
    turns = [{"from": n, **{k: t[k] for k in ("role", "content")}} for n, t in enumerate(shown["input"]["turns"])]
    edit = {"base": shown["updated_at"], "turns": turns}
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
    sign_in(client, "aayush")
    assert client.post(f"/api/test-cases/{case_id}/archive/").json()["status"] == "archived"
    assert case_id not in _listed(client)
    sign_in(client, "suraj")
    edit = {"base": cases.stamp(langfuse.items[case_id]), "description": "Changed while archived"}
    assert client.put(f"/api/test-cases/{case_id}/", json=edit).status_code == 409
    assert client.post(f"/api/test-cases/{case_id}/restore/").json()["status"] == "restored"
    stored = langfuse.items[case_id]
    assert case_id in _listed(client) and stored.input == CASE and stored.status == "ACTIVE"
    history = [(h["action"], h["by"]) for h in stored.metadata["history"]]
    assert history == [("archived", "aayush"), ("restored", "suraj")]


def test_only_an_access_token_from_the_screens_keycloak_client_signs_in(setup, monkeypatch):
    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa
    from app.auth import tester_auth

    client, langfuse = setup
    client.app.dependency_overrides.clear()
    issuer = "https://keycloak.test/auth/realms/amul"
    key, other_key = (rsa.generate_private_key(public_exponent=65537, key_size=2048) for _ in range(2))
    keys = SimpleNamespace(get_signing_key_from_jwt=lambda token: SimpleNamespace(key=key.public_key()))
    monkeypatch.setitem(tester_auth._keys, issuer, keys)
    good = {"iss": issuer, "sub": "kc-1", "typ": "Bearer", "azp": "amul-test-cases", "given_name": "Yash",
            "exp": datetime.now(timezone.utc) + timedelta(minutes=5)}

    def sent(claims=None, signer=key, token=None):
        token = token or jwt.encode(claims or good, signer, algorithm="RS256")
        return client.post("/api/test-cases/", json=CASE, headers={"Authorization": f"Bearer {token}"})

    monkeypatch.setattr(settings, "test_cases_login_issuer", None)
    assert sent().status_code == 503  # not configured
    monkeypatch.setattr(settings, "test_cases_login_issuer", issuer + "/")
    monkeypatch.setattr(settings, "test_cases_login_client_id", "amul-test-cases")
    stored = sent().json()["id"]
    assert langfuse.items[stored].input["submitted_by"] == "yash"
    named = {**good, "given_name": None, "preferred_username": "Vishal.P"}
    assert langfuse.items[sent(named).json()["id"]].input["submitted_by"] == "vishal.p"
    refused = [{**good, "azp": "previews-panel"}, {**good, "typ": "ID"}, {**good, "iss": issuer + "x"},
               {**good, "exp": datetime.now(timezone.utc) - timedelta(minutes=1)}]
    assert [sent(claims).status_code for claims in refused] == [401] * 4
    assert sent(signer=other_key).status_code == 401 and sent(token="not-a-token").status_code == 401
    assert client.post("/api/test-cases/", json=CASE).status_code == 401
    keys.get_signing_key_from_jwt = lambda token: (_ for _ in ()).throw(jwt.PyJWKClientConnectionError("down"))
    assert sent().status_code == 503 and len(langfuse.items) == 2
