"""Golden-set run results (/api/evals/) with a fake Langfuse client. No network."""
import os
import urllib.parse
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langfuse.api import DatasetStatus

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from app.auth.tester_auth import get_tester  # noqa: E402
from app.config import settings  # noqa: E402
from app.routers import evals  # noqa: E402
from app.services import evals as evals_service  # noqa: E402
from app.services import test_cases as cases  # noqa: E402

T0 = datetime(2026, 11, 28, 10, tzinfo=timezone.utc)
RUN = "weekly-2026-11-28-884fa0c"
CASE_ID = "11111111-1111-5111-8111-111111111111"
GONE_ID = "22222222-2222-5222-8222-222222222222"


class NotFound(Exception):
    status_code = 404


def at(minutes):
    return T0 + timedelta(minutes=minutes)


def paged(rows):
    return NS(data=rows, meta=NS(total_pages=1))


def score(name, value, minutes, comment=""):
    return NS(name=name, value=value, timestamp=at(minutes), comment=comment, metadata={"prompt_version": 1})


def trace(trace_id, question, reply, minutes, session="s1", scores=(), tools=()):
    return NS(id=trace_id, input=question, output=reply, timestamp=at(minutes), session_id=session,
              scores=list(scores), observations=list(tools))


class FakeLangfuse:
    def __init__(self):
        turns = [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "R1"},
                 {"role": "user", "content": "Q2"}, {"role": "assistant", "content": "R2"}]
        self.items = {CASE_ID: NS(
            id=CASE_ID, status=DatasetStatus.ACTIVE, created_at=T0, updated_at=T0,
            metadata={"label": {"category": "union_schemes"}},
            input={"submitted_by": "yash", "language": "en", "persona": "farmer",
                   "description": "Farmer on 9876543210", "turns": turns})}
        tool = NS(type="TOOL", name="get_union_scheme_data", metadata={"amul.tool_status": "success"},
                  input={"scheme_name": None}, output="Rs 100", start_time=at(1))
        self.traces = {
            "t1": trace("t1", "Q1", "Call 9876543210", 1, tools=[tool]),
            "tx": trace("tx", "another call in the session", "noise", 2),
            "t2": trace("t2", "Q2", "A2", 3, scores=[
                score("golden_brevity", 3, 10, "first try"), score("golden_brevity", 5, 20, "rerun"),
                score("user_feedback", 1, 5)]),
            "g1": trace("g1", "Q", "A", 4, session="s2", scores=[score("golden_brevity", 4, 10)]),
        }
        self.edited = {}
        self.versions_unreadable = False
        self.left_out = set()  # cases Langfuse's copy at a version doesn't have
        self.run_items = [NS(dataset_item_id=CASE_ID, trace_id="t2", created_at=at(30)),
                          NS(dataset_item_id=GONE_ID, trace_id="g1", created_at=at(31))]
        self.async_api = NS(
            datasets=NS(get=self.get_dataset, get_runs=self.get_runs),
            dataset_run_items=NS(list=self.list_run_items),
            dataset_items=NS(get=self.get_item, list=self.list_items),
            trace=NS(get=self.get_trace),
            sessions=NS(get=self.get_session),
            prompts=NS(list=self.list_prompts, get=self.get_prompt),
        )

    async def get_dataset(self, name):
        return NS(id="ds")

    async def get_runs(self, *, dataset_name, page, limit):
        return paged([NS(name="weekly-2026-11-21-abc1234", description=None, created_at=at(-10000)),
                      NS(name=RUN, description="Golden set on dev", created_at=T0),
                      NS(name="replay-20261106-perfarmer", description=None, created_at=at(-30000))])

    async def list_run_items(self, *, dataset_id, run_name, page, limit):
        return paged(self.run_items if run_name == RUN else [])

    async def get_item(self, item_id):
        if item_id not in self.items:
            raise NotFound()
        return self.edited[item_id][1] if item_id in self.edited else self.items[item_id]

    async def list_items(self, *, dataset_name, version, page, limit):
        if self.versions_unreadable:
            raise RuntimeError("Langfuse could not read the dataset at that version")
        # An item edited later (self.edited: id -> (when, item)) shows its edit from then on.
        return paged([self.edited[i][1] if i in self.edited and version >= self.edited[i][0] else item
                      for i, item in self.items.items() if i not in self.left_out])

    async def get_trace(self, trace_id, fields=None):
        return self.traces[trace_id]

    async def get_session(self, session_id):
        return NS(traces=[t for t in self.traces.values() if t.session_id == session_id])

    async def list_prompts(self, *, page, limit):
        return paged([NS(name="golden-validation/fluency", versions=[1]), NS(name="labeller", versions=[2]),
                      NS(name="golden-validation/brevity", versions=[1, 3])])

    async def get_prompt(self, name, label=None):
        if name != urllib.parse.quote("golden-validation/brevity", safe=""):
            raise NotFound()
        return NS(prompt="Judge in {{language}} for a {{persona}}: {{turns}}", version=3)


@pytest.fixture
def client(monkeypatch):
    langfuse = FakeLangfuse()
    monkeypatch.setattr(cases, "get_langfuse_client", lambda: langfuse)
    monkeypatch.setattr(settings, "test_cases_raw_dataset", "cases")
    app = FastAPI()
    app.include_router(evals.router, prefix="/api")
    app.dependency_overrides[get_tester] = lambda: {"sub": "kc-1", "id": "suraj"}
    return TestClient(app)


def test_only_weekly_runs_are_listed_newest_first(client):
    assert [r["name"] for r in client.get("/api/evals/runs/").json()["runs"]] == [RUN, "weekly-2026-11-21-abc1234"]
    assert client.get("/api/evals/runs/replay-20261106-perfarmer/").status_code == 404


def test_a_run_gives_each_judges_latest_score_per_case(client):
    got = client.get(f"/api/evals/runs/{RUN}/").json()
    rows = {r["short"]: r for r in got["cases"]}
    case = rows[CASE_ID[:8]]
    assert (case["category"], case["tester"], case["status"]) == ("union_schemes", "yash", "ACTIVE")
    assert case["description"] == "Farmer on ******3210"
    assert case["judges"] == {"brevity": {"score": 5, "reason": "rerun", "prompt_version": 1}}
    assert rows[GONE_ID[:8]]["status"] == "MISSING"
    assert got["summary"] == {"cases": 2, "judges": {"brevity": {"mean": 4.5, "scored": 2}}}
    assert client.get("/api/evals/runs/no-such-run/").status_code == 404


def test_a_case_gives_each_turn_its_reference_reply_and_tools(client):
    got = client.get(f"/api/evals/runs/{RUN}/cases/{CASE_ID}/").json()
    turns = got["turns"]
    assert [(t["question"], t["reference"], t["trace_id"]) for t in turns] == [("Q1", "R1", "t1"), ("Q2", "R2", "t2")]
    assert turns[0]["reply"] == "Call ******3210"
    assert turns[0]["tools"] == [{"name": "get_union_scheme_data", "status": "success",
                                  "input": '{"scheme_name": null}', "output": "Rs 100"}]
    assert got["judges"]["brevity"]["score"] == 5
    assert client.get(f"/api/evals/runs/{RUN}/cases/{GONE_ID[:8]}/").status_code == 404
    # Two answers in a row make one reference.
    turns = cases.get_langfuse_client().items[CASE_ID].input["turns"]
    turns.insert(2, {"role": "assistant", "content": "R1, then more"})
    got = client.get(f"/api/evals/runs/{RUN}/cases/{CASE_ID}/").json()
    assert [t["reference"] for t in got["turns"]] == ["R1\n\nR1, then more", "R2"]


# Edited after the run, or while it went on (after this case's turn, before the run's last one).
@pytest.mark.parametrize("edited_at", [40, 30.5])
def test_a_case_edited_after_the_run_shows_as_the_run_had_it(client, edited_at):
    langfuse = cases.get_langfuse_client()
    old = langfuse.items[CASE_ID]
    turns = [{"role": "user", "content": "Q1, asked better"}, {"role": "assistant", "content": "R1, fixed"},
             *old.input["turns"][2:]]
    langfuse.edited[CASE_ID] = (at(edited_at), NS(**{**vars(old), "updated_at": at(edited_at), "input": {
        **old.input, "description": "Edited later", "turns": turns}}))
    row = {r["id"]: r for r in client.get(f"/api/evals/runs/{RUN}/").json()["cases"]}[CASE_ID]
    assert row["description"] == "Farmer on ******3210"
    got = client.get(f"/api/evals/runs/{RUN}/cases/{CASE_ID}/").json()
    shown = [(t["question"], t["reference"], t["trace_id"]) for t in got["turns"]]
    assert shown == [("Q1", "R1", "t1"), ("Q2", "R2", "t2")]
    # When Langfuse can't give the copies from then, the run is not shown with today's.
    langfuse.versions_unreadable = True
    assert client.get(f"/api/evals/runs/{RUN}/cases/{CASE_ID}/").status_code == 503
    assert client.get(f"/api/evals/runs/{RUN}/").status_code == 503
    # Nor when its copy from then lacks the case: today's, edited since, doesn't stand in. The case
    # says why, and the run's list shows it with no text of today's, next to the other cases.
    langfuse.versions_unreadable = False
    langfuse.left_out.add(CASE_ID)
    refused = client.get(f"/api/evals/runs/{RUN}/cases/{CASE_ID}/")
    assert refused.status_code == 409 and "no copy of it from then" in refused.json()["detail"]
    rows = {r["id"]: r for r in client.get(f"/api/evals/runs/{RUN}/").json()["cases"]}
    assert rows[CASE_ID]["status"] == "NO_RUN_COPY" and "description" not in rows[CASE_ID]
    assert rows[CASE_ID]["judges"]["brevity"]["score"] == 5 and rows[GONE_ID]["status"] == "MISSING"
    # Today's copy stands in when it hasn't changed since the run.
    langfuse.edited.clear()
    got = client.get(f"/api/evals/runs/{RUN}/cases/{CASE_ID}/").json()
    assert [(t["question"], t["reference"]) for t in got["turns"]] == [("Q1", "R1"), ("Q2", "R2")]
    assert client.get(f"/api/evals/runs/{RUN}/").status_code == 200


def test_a_judge_test_run_scores_the_case_as_the_run_had_it_and_saves_nothing(client, monkeypatch):
    sent = []

    async def complete(prompt, role="user", json_mode=True, max_tokens=None):
        sent.append((prompt, role, json_mode, max_tokens))
        return '{"score": "4", "reasoning": "Clear, but call 9876543210 first."}'

    monkeypatch.setattr(cases, "_complete", complete)
    monkeypatch.setenv("SCENARIO_GEMMA_BASE_URL", "http://llm")
    monkeypatch.setenv("LITELLM_API_KEY", "x")
    judges = client.get("/api/evals/judges/").json()["judges"]
    assert judges == [{"id": "brevity", "version": 3}, {"id": "fluency", "version": 1}]
    url = f"/api/evals/runs/{RUN}/cases/{CASE_ID}/judge/"
    got = client.post(url, json={"judge": "brevity"}).json()
    assert got == {"judge": "brevity", "prompt_version": 3, "score": "4", "reason": "Clear, but call ******3210 first."}
    # The judge sees the run's own questions and replies, unmasked, as the weekly run sent them.
    prompt, role, json_mode, max_tokens = sent[0]
    assert prompt.startswith("Judge in en for a farmer: ") and (role, json_mode, max_tokens) == ("system", False, 512)
    assert '{"role":"assistant","content":"Call 9876543210"}' in prompt and "another call" not in prompt
    # A question the run has no reply to leaves the case unjudged, not judged on the rest.
    cases.get_langfuse_client().traces["t1"] = trace("t1", "Q1, never asked", "x", 1)
    got = client.post(url, json={"judge": "brevity"}).json()
    assert got["score"] is None and "no reply" in got["reason"] and len(sent) == 1
    for empty in (None, "", "  "):  # a turn the run answered with nothing is no reply either
        cases.get_langfuse_client().traces["t1"] = trace("t1", "Q1", empty, 1)
        assert client.post(url, json={"judge": "brevity"}).json()["score"] is None and len(sent) == 1
    # A judge scoped to Gujarati cases never sends this English case to the model.
    monkeypatch.setattr(evals_service, "_SCOPE", {"brevity": {"language": "gu"}})
    assert client.post(url, json={"judge": "brevity"}).json()["score"] == "not_applicable" and len(sent) == 1
    assert client.post(url, json={"judge": "politeness"}).status_code == 404
    assert client.post(url, json={}).status_code == 400
    monkeypatch.setattr(evals_service, "_JUDGE_CALLS_PER_HOUR", 0)
    assert client.post(url, json={"judge": "brevity"}).status_code == 429
    monkeypatch.delenv("LITELLM_API_KEY")
    assert client.post(url, json={"judge": "brevity"}).status_code == 503


def test_a_judge_reads_a_conversation_sent_to_it_masked_and_saves_nothing(client, monkeypatch):
    sent = []

    async def complete(prompt, role="user", json_mode=True, max_tokens=None):
        sent.append(prompt)
        return '{"score": "2", "reason": "Gives no amount."}'

    monkeypatch.setattr(cases, "_complete", complete)
    monkeypatch.setenv("SCENARIO_GEMMA_BASE_URL", "http://llm")
    monkeypatch.setenv("LITELLM_API_KEY", "x")
    turns = [{"role": "user", "content": "My number is 9876543210, what is the fee?"},
             {"role": "assistant", "content": "Ask your society."}]
    body = {"judge": "brevity", "turns": turns, "language": "en", "persona": "farmer"}
    got = client.post("/api/evals/judge/", json=body).json()
    assert got == {"judge": "brevity", "prompt_version": 3, "score": "2", "reason": "Gives no amount."}
    # The answer typed is judged as the bot's reply; the number never reaches the model.
    assert '{"role":"assistant","content":"Ask your society."}' in sent[0] and "9876543210" not in sent[0]
    assert client.post("/api/evals/judge/", json={**body, "turns": turns[:1]}).status_code == 400
    too_long = [turns[0], {"role": "assistant", "content": "x" * 40_001}]
    assert client.post("/api/evals/judge/", json={**body, "turns": too_long}).status_code == 400
    assert client.post("/api/evals/judge/", json={**body, "judge": "politeness"}).status_code == 404
    monkeypatch.setattr(evals_service, "_SCOPE", {"brevity": {"language": "gu"}})
    assert client.post("/api/evals/judge/", json=body).json()["score"] == "not_applicable" and len(sent) == 1
