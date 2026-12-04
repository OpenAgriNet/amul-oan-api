"""Golden-set run results for the dev test-case screen.

Mounted with the test-case route (TEST_CASES_ROUTE_ENABLED, main.py) and behind the same
login. GET /runs/ lists the runs, GET /runs/{run}/ gives one row per case with each judge's
latest score and reason, and GET /runs/{run}/cases/{case_id}/ gives that case turn by turn:
question, reference, the bot's reply, and the tools it ran with their status. Text is masked
like the case list. Nothing here writes to Langfuse.

GET /judges/ lists the judges, and POST /runs/{run}/cases/{case_id}/judge/ is a test run of one
of them on one case: it calls the model and returns the verdict without saving it. The screen
calls it once per case, a few at a time; each person has an hourly cap (429 past it).
POST /judge/ does the same on a conversation sent with it, to see how a judge reads any input.
"""
from typing import Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.auth.jwt_auth import get_chat_user
from app.services import evals
from app.services import test_cases as cases
from helpers.utils import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/evals", tags=["evals"], dependencies=[Depends(get_chat_user)])


def _error(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"status": "error", "detail": detail})


async def _read(read, *args, failed: str = "Run results are unavailable") -> JSONResponse:
    """503 with no store or when Langfuse (or the judge) fails, 404 for an unknown run, case or judge,
    409 for a case edited since its run that Langfuse has no copy of from then."""
    store = cases.store()
    if store is None:
        return _error(503, "Test case store is not configured")
    try:
        return JSONResponse(await read(*store, *args))
    except evals.NotFound:
        return _error(404, "Run, case or judge not found")
    except evals.NoCopyFromRun:
        return _error(409, "This case was edited after the run, and Langfuse has no copy of it from then.")
    except Exception as exc:
        logger.error("evals read_failed what=%s error=%s", read.__name__, type(exc).__name__)
        return _error(503, failed)


@router.get("/runs/")
async def runs():
    """{runs: [{name, description, created_at}]}, newest first."""
    return await _read(evals.list_runs)


@router.get("/runs/{run_name}/")
async def run(run_name: str):
    """{run, summary: {cases, judges: {judge: {mean, scored}}}, cases: [{id, short, status,
    category, tester, language, persona, description, trace_id,
    judges: {judge: {score, reason, prompt_version}}}]}."""
    return await _read(evals.run_detail, run_name)


@router.get("/runs/{run_name}/cases/{case_id}/")
async def run_case(run_name: str, case_id: str):
    """{run, case, session_id, judges, turns: [{n, question, reference, reply, trace_id,
    tools: [{name, status, input, output}]}]}. A turn whose trace is not found has
    reply and trace_id null."""
    return await _read(evals.case_result, run_name, case_id)


@router.get("/judges/")
async def judges():
    """{judges: [{id, version}]}: the golden-validation/<judge> prompts in Langfuse."""
    return await _read(evals.list_judges)


_JUDGE_FAILED = "The judge did not answer. Try again."
_MAX_CONVERSATION_CHARS = 40_000


async def _judge_body(request: Request) -> Optional[dict]:
    """The request's JSON object when it names a judge, else None."""
    try:
        body = await request.json()
    except (ValueError, RecursionError):
        return None
    return body if isinstance(body, dict) and isinstance(body.get("judge"), str) and body["judge"] else None


def _judge_refusal(user: dict) -> Optional[JSONResponse]:
    """503 while the judge model is not configured, 429 past the hourly cap; this counts the call."""
    if not cases.labeller_on():
        return _error(503, "The judge model is not configured on this server")
    if not evals.judge_allowed(str(user.get("sub") or user.get("phone") or "unknown")):
        return _error(429, "Too many judge calls this hour. Try again later.")
    return None


@router.post("/runs/{run_name}/cases/{case_id}/judge/")
async def judge_case(run_name: str, case_id: str, request: Request, user: dict = Depends(get_chat_user)):
    """Body {judge}. A test run of that judge's latest prompt on the case as the run replayed it:
    {judge, score, reason, prompt_version}. Not saved. 400 without a judge, 503 while the judge
    model is not configured, 429 past the hourly cap."""
    body = await _judge_body(request)
    if body is None:
        return _error(400, "Send {\"judge\": \"<judge id>\"}")
    return _judge_refusal(user) or await _read(evals.judge_case, run_name, case_id, body["judge"], failed=_JUDGE_FAILED)


@router.post("/judge/")
async def judge_conversation(request: Request, user: dict = Depends(get_chat_user)):
    """Body {judge, turns: [{role, content}], language, persona}. A test run of that judge's latest
    prompt on the conversation sent: {judge, score, reason, prompt_version}. Its assistant turns
    are judged as the bot's replies. Not saved. 400 for a body it can't judge, 503 while the judge
    model is not configured, 429 past the hourly cap."""
    body = await _judge_body(request)
    turns = body.get("turns") if body else None
    language, persona = (body.get("language", ""), body.get("persona", "")) if body else ("", "")
    if not (
        isinstance(turns, list) and 0 < len(turns) <= 100
        and all(isinstance(t, dict) and t.get("role") in ("user", "assistant")
                and isinstance(t.get("content"), str) and t["content"].strip() for t in turns)
        and {t["role"] for t in turns} == {"user", "assistant"}
        and sum(len(t["content"]) for t in turns) <= _MAX_CONVERSATION_CHARS
        and isinstance(language, str) and len(language) <= 8 and isinstance(persona, str) and len(persona) <= 16
    ):
        return _error(400, "Send a judge and a conversation with at least one question and one answer, "
                           f"up to {_MAX_CONVERSATION_CHARS:,} characters")
    turns = [{"role": t["role"], "content": t["content"]} for t in turns]
    return _judge_refusal(user) or await _read(
        evals.judge_conversation, body["judge"], turns, language, persona, failed=_JUDGE_FAILED)
