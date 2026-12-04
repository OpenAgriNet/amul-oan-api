"""Results of golden-set runs on dev, read from Langfuse for the test-case screen.

A run is a Langfuse dataset run on the test-case dataset, named like weekly-<date>-<commit>.
Each run item links one case to the trace of its last replayed turn, and the judges' scores
sit on that trace as golden_<judge>, with the judge's reason in the comment. The case's other
turns share that trace's session; each is matched to the case by its question. A case is read
as it was when the run recorded it, so an edit made since doesn't put a new reference next to an
old reply. Nothing here writes to Langfuse, and what it returns is masked like the case list.

judge_case is a test run: it scores one case of a run with one judge's latest prompt
(golden-validation/<judge>) through LiteLLM, with the weekly run's settings, and returns the
verdict without saving it, so a judge can be tried before its scores are trusted.
judge_conversation does the same on a conversation given to it instead of a run's.

Only weekly-* runs are served: they replay the cases as fake fixture farmers. Other runs on the
dataset (judge experiments, early replays) may hold other data and stay in Langfuse.
"""
import asyncio
import json
import re
import statistics
import time
import urllib.parse
from typing import Any, Optional

from app.services import test_cases as cases
from helpers.utils import get_logger

logger = get_logger(__name__)

RUN_PREFIX = "weekly-"
JUDGE_PREFIX = "golden_"
JUDGE_PROMPT_PREFIX = "golden-validation/"
_PARALLEL = 8  # Langfuse reads at a time
# The judge prompts' own scope rules, applied before the model is asked, as in the weekly run:
# these judge only Gujarati cases, and persona adherence only Gujarati farmer cases.
_SCOPE = {
    "fluency": {"language": "gu"},
    "language_purity": {"language": "gu"},
    "persona_adherence": {"language": "gu", "persona": "farmer"},
}
_VERDICTS = {"1", "2", "3", "4", "5", "not_applicable", "insufficient_evidence"}
# Judge calls spend model time, and any dev login can make them: a few at a time for the whole
# process, and a cap per person per hour (a full test run of 75 cases fits several times).
_JUDGE_CALLS = 4
_JUDGE_CALLS_PER_HOUR = 400
_judging = None
_calls: dict = {}


class NotFound(Exception):
    """No such run, or no such case in the run."""


class NoCopyFromRun(Exception):
    """Langfuse has no copy of a case from its run, and today's was edited since (409)."""


async def _pages(fetch, **kwargs) -> list:
    page, rows = 1, []
    while True:
        batch = await fetch(page=page, limit=100, **kwargs)
        rows += batch.data
        if page >= batch.meta.total_pages:
            return rows
        page += 1


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _clip(value: Any, limit: int) -> str:
    return cases.mask(_text(value) if value is not None else "")[:limit]


def _judges(trace: Any) -> dict:
    """Each judge's latest score on a trace, with its reason and prompt version."""
    latest = {}
    for score in sorted(trace.scores or [], key=lambda s: s.timestamp):
        value = getattr(score, "value", None)
        if score.name.startswith(JUDGE_PREFIX) and isinstance(value, (int, float)):
            meta = score.metadata if isinstance(score.metadata, dict) else {}
            latest[score.name[len(JUDGE_PREFIX):]] = {
                "score": value,
                "reason": cases.mask(score.comment or ""),
                "prompt_version": meta.get("prompt_version"),
            }
    return latest


def _case(item: Any, case_id: str) -> dict:
    if item is None:  # deleted from the dataset after the run
        return {"id": case_id, "short": case_id[:8], "status": "MISSING"}
    body = item.input if isinstance(item.input, dict) else {}
    label = item.metadata.get("label") if isinstance(item.metadata, dict) else None
    return {
        "id": item.id,
        "short": item.id[:8],
        "status": getattr(item.status, "value", item.status),
        "category": label.get("category") if isinstance(label, dict) else None,
        "tester": body.get("submitted_by"),
        "language": body.get("language"),
        "persona": body.get("persona"),
        "description": cases.mask(body.get("description") or ""),
    }


async def _run_items(client: Any, name: str, run_name: str) -> list:
    """The run's items, the newest one per case."""
    if not run_name.startswith(RUN_PREFIX):
        raise NotFound(run_name)
    api = client.async_api
    try:
        dataset = await api.datasets.get(name)
        items = await _pages(api.dataset_run_items.list, dataset_id=dataset.id, run_name=run_name)
    except Exception as exc:
        if getattr(exc, "status_code", None) == 404:
            raise NotFound(run_name) from exc
        raise
    newest = {}
    for item in sorted(items, key=lambda i: i.created_at):
        newest[item.dataset_item_id] = item
    if not newest:
        raise NotFound(run_name)
    return list(newest.values())


async def _cases_at(client: Any, name: str, version: Any) -> dict:
    """The dataset's cases as they were at that time, archived ones too, by id. When Langfuse
    can't say, this raises (503) rather than let today's copies, maybe edited since, stand next
    to the run's replies."""
    items = await _pages(client.async_api.dataset_items.list, dataset_name=name, version=version)
    return {item.id: item for item in items}


def _edited_after(item: Any, when: Any) -> bool:
    changed = getattr(item, "updated_at", None)
    return changed is None or changed > when


async def _case_at(client: Any, name: str, run_item: Any, then: Optional[dict] = None) -> Any:
    """The case as it was when its run item was written: from then (the dataset at a time at or
    after it) when it hasn't changed since, else from the dataset at its own turn. Today's copy
    stands in only when it hasn't changed since either; one edited since raises NoCopyFromRun
    rather than stand next to the run's replies. None for a case deleted since."""
    case_id, when = run_item.dataset_item_id, run_item.created_at
    item = (then or {}).get(case_id)
    if item is None or _edited_after(item, when):
        item = (await _cases_at(client, name, when)).get(case_id)
    if item is None:
        item = await cases.get_item(client, case_id)
        if item is not None and _edited_after(item, when):
            raise NoCopyFromRun(case_id)
    return item


async def list_runs(client: Any, name: str) -> dict:
    """The dataset's runs, newest first."""
    try:
        runs = await _pages(client.async_api.datasets.get_runs, dataset_name=name)
    except Exception as exc:
        if getattr(exc, "status_code", None) == 404:
            return {"runs": []}
        raise
    runs = sorted((r for r in runs if r.name.startswith(RUN_PREFIX)), key=lambda r: r.created_at, reverse=True)
    return {"runs": [
        {"name": r.name, "description": cases.mask(r.description or ""), "created_at": r.created_at.isoformat()}
        for r in runs
    ]}


async def run_detail(client: Any, name: str, run_name: str) -> dict:
    """One row per case of a run, each judge's latest score on it, and each judge's mean."""
    items = await _run_items(client, name, run_name)
    then = await _cases_at(client, name, max(i.created_at for i in items))
    gate = asyncio.Semaphore(_PARALLEL)

    async def row(run_item: Any) -> dict:
        async with gate:
            # As it was at its own turn, as its detail shows it, even if edited while the run went on.
            # A case with no copy from then shows as such, with no text of today's; the rest still read.
            try:
                case = _case(await _case_at(client, name, run_item, then), run_item.dataset_item_id)
            except NoCopyFromRun:
                case = {**_case(None, run_item.dataset_item_id), "status": "NO_RUN_COPY"}
            try:
                trace = await client.async_api.trace.get(run_item.trace_id, fields="core,scores")
            except Exception as exc:  # one unreadable trace leaves the rest of the run readable
                logger.warning("evals trace_unreadable run=%s case=%s trace=%s error=%s",
                               run_name, run_item.dataset_item_id, run_item.trace_id, type(exc).__name__)
                trace = None
        return {
            **case,
            "trace_id": run_item.trace_id,
            "judges": _judges(trace) if trace else {},
        }

    rows = await asyncio.gather(*(row(i) for i in items))
    scores = {}
    for r in rows:
        for judge, verdict in r["judges"].items():
            scores.setdefault(judge, []).append(verdict["score"])
    summary = {judge: {"mean": round(statistics.mean(v), 2), "scored": len(v)} for judge, v in sorted(scores.items())}
    return {"run": run_name, "cases": rows, "summary": {"cases": len(rows), "judges": summary}}


def _replied(trace: Any) -> bool:
    """Whether the run got a reply on this turn: a trace whose output isn't empty."""
    return trace is not None and trace.output is not None and bool(_text(trace.output).strip())


def _tools(trace: Any) -> list:
    tools = []
    for obs in sorted(trace.observations or [], key=lambda o: str(o.start_time)):
        meta = obs.metadata if isinstance(obs.metadata, dict) else {}
        status = meta.get("amul.tool_status")
        if obs.type == "TOOL" or status:
            tools.append({
                "name": obs.name,
                "status": status,
                "input": _clip(obs.input, 300),
                "output": _clip(obs.output, 600),
            })
    return tools


async def _replayed(client: Any, name: str, run_name: str, case_id: str) -> tuple:
    """A case of a run: its dataset item, its last-turn trace, its (question, reference) pairs,
    and for each pair the trace of the run that asked that question, or None."""
    api = client.async_api
    run_item = next((i for i in await _run_items(client, name, run_name) if i.dataset_item_id == case_id), None)
    if run_item is None:
        raise NotFound(case_id)
    item = await _case_at(client, name, run_item)
    last = await api.trace.get(run_item.trace_id, fields="core,scores")
    traces = (await api.sessions.get(last.session_id)).traces if last.session_id else [last]
    traces = sorted(traces, key=lambda t: t.timestamp)

    body = item.input if item is not None and isinstance(item.input, dict) else {}
    pairs = []
    for turn in body.get("turns") or []:
        if turn.get("role") == "user":
            pairs.append({"question": _text(turn.get("content") or ""), "reference": None})
        elif turn.get("role") == "assistant" and pairs:  # answers in a row make one reference
            answer, before = _text(turn.get("content") or ""), pairs[-1]["reference"]
            pairs[-1]["reference"] = answer if before is None else f"{before}\n\n{answer}"

    # A turn is the first unused trace that asked its question; with none, it has no reply.
    unused, matched = list(traces), []
    for pair in pairs:
        hit = next((t for t in unused if _text(t.input).strip() == pair["question"].strip()), None)
        if hit is not None:
            unused.remove(hit)
        matched.append(hit)
    return item, last, pairs, matched


async def case_result(client: Any, name: str, run_name: str, case_id: str) -> dict:
    """One case of a run, turn by turn: question, reference, reply and the tools behind it."""
    api = client.async_api
    item, last, pairs, matched = await _replayed(client, name, run_name, case_id)
    gate = asyncio.Semaphore(_PARALLEL)

    async def full(trace: Any) -> Any:
        if trace is None:
            return None
        async with gate:
            return await api.trace.get(trace.id, fields="core,io,observations")

    details = await asyncio.gather(*(full(t) for t in matched))
    turns = [{
        "n": n,
        "question": cases.mask(pair["question"]),
        "reference": cases.mask(pair["reference"]) if pair["reference"] is not None else None,
        "reply": _clip(trace.output, 20000) if trace else None,
        "trace_id": trace.id if trace else None,
        "tools": _tools(trace) if trace else [],
    } for n, (pair, trace) in enumerate(zip(pairs, details), 1)]
    return {
        "run": run_name,
        "case": _case(item, case_id),
        "session_id": last.session_id,
        "judges": _judges(last),
        "turns": turns,
    }


async def list_judges(client: Any, name: str) -> dict:
    """The judges in Langfuse (golden-validation/<judge> prompts) and each one's latest version."""
    metas = await _pages(client.async_api.prompts.list)
    judges = [
        {"id": m.name[len(JUDGE_PROMPT_PREFIX):], "version": max(m.versions) if m.versions else None}
        for m in metas if m.name.startswith(JUDGE_PROMPT_PREFIX)
    ]
    return {"judges": sorted(judges, key=lambda j: j["id"])}


def judge_allowed(user: str) -> bool:
    """Counts one judge call for this person; False once they reached this hour's cap."""
    now = time.monotonic()
    recent = [t for t in _calls.get(user, []) if now - t < 3600]
    allowed = len(recent) < _JUDGE_CALLS_PER_HOUR
    _calls[user] = recent + [now] if allowed else recent
    return allowed


def _verdict(reply: Any) -> tuple:
    match = re.search(r"\{.*\}", reply if isinstance(reply, str) else "", re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except ValueError:
        data = {}
    data = data if isinstance(data, dict) else {}
    score = str(data.get("score", "")).strip()
    return (score if score in _VERDICTS else None), str(data.get("reason") or data.get("reasoning") or "")[:600]


async def _judge(client: Any, judge: str, turns: list, language: str, persona: str) -> dict:
    """One judge's latest prompt on a conversation, with the weekly run's settings: {judge, score,
    reason, prompt_version}. score is "1".."5", not_applicable or insufficient_evidence, or null for
    a reply the judge didn't give in its format. Nothing is saved."""
    global _judging
    if not isinstance(judge, str) or not re.fullmatch(r"[a-z0-9_]{1,64}", judge):
        raise NotFound(str(judge))
    try:
        prompt = await client.async_api.prompts.get(
            urllib.parse.quote(JUDGE_PROMPT_PREFIX + judge, safe=""), label="latest")
    except Exception as exc:
        if getattr(exc, "status_code", None) == 404:
            raise NotFound(judge) from exc
        raise
    result = {"judge": judge, "prompt_version": prompt.version}
    if any({"language": language, "persona": persona}[key] != value for key, value in _SCOPE.get(judge, {}).items()):
        reason = "Out of this judge's scope (language or persona); not sent to it."
        return {**result, "score": "not_applicable", "reason": reason}
    if not turns:  # only a run's case can come without one: the route refuses an empty conversation
        return {**result, "score": None, "reason": "Some questions of this case got no reply in the run, so it "
                                                   "was not judged."}
    filled = (prompt.prompt.replace("{{turns}}", json.dumps(turns, ensure_ascii=False, separators=(",", ":")))
              .replace("{{language}}", language).replace("{{persona}}", persona))
    if _judging is None:
        _judging = asyncio.Semaphore(_JUDGE_CALLS)
    async with _judging:
        reply = await cases._complete(filled, role="system", json_mode=False, max_tokens=512)
    score, reason = _verdict(reply)
    return {**result, "score": score, "reason": cases.mask(reason)}


async def judge_case(client: Any, name: str, run_name: str, case_id: str, judge: str) -> dict:
    """A test run of one judge on one case of a run, as the run replayed it."""
    item, _, _, matched = await _replayed(client, name, run_name, case_id)
    body = item.input if item is not None and isinstance(item.input, dict) else {}
    # The conversation as the run had it: each question as sent and the reply given. A question
    # the run has no reply to (no trace, or an empty one) leaves the case unjudged, rather than
    # judged on the rest of it.
    turns = []
    if all(_replied(trace) for trace in matched):
        for trace in matched:
            turns += [{"role": "user", "content": _text(trace.input)},
                      {"role": "assistant", "content": _text(trace.output)}]
    return await _judge(client, judge, turns, str(body.get("language") or ""), str(body.get("persona") or ""))


async def judge_conversation(client: Any, name: str, judge: str, turns: list, language: str, persona: str) -> dict:
    """A test run of one judge on a conversation given to it (typed, or brought in from a chat).
    Its answers are judged as the bot's replies. The text is masked before the model reads it, as
    for the labeller."""
    masked = [{"role": turn["role"], "content": cases.mask(turn["content"])} for turn in turns]
    return await _judge(client, judge, masked, language, persona)
