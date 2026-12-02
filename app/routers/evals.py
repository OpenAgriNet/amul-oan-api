"""Golden-set run results for the dev test-case screen. Read-only.

Mounted with the test-case route (TEST_CASES_ROUTE_ENABLED, main.py) and behind the same
login. GET /runs/ lists the runs, GET /runs/{run}/ gives one row per case with each judge's
latest score and reason, and GET /runs/{run}/cases/{case_id}/ gives that case turn by turn:
question, reference, the bot's reply, and the tools it ran with their status. Text is masked
like the case list. Nothing here writes to Langfuse or calls a model.
"""
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.auth.jwt_auth import get_chat_user
from app.services import evals
from app.services import test_cases as cases
from helpers.utils import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/evals", tags=["evals"], dependencies=[Depends(get_chat_user)])


def _error(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"status": "error", "detail": detail})


async def _read(read, *args) -> JSONResponse:
    """503 with no store or when Langfuse fails, 404 for an unknown run or case."""
    store = cases.store()
    if store is None:
        return _error(503, "Test case store is not configured")
    try:
        return JSONResponse(await read(*store, *args))
    except evals.NotFound:
        return _error(404, "Run or case not found")
    except Exception as exc:
        logger.error("evals read_failed what=%s error=%s", read.__name__, type(exc).__name__)
        return _error(503, "Run results are unavailable")


@router.get("/runs/")
async def runs():
    """{runs: [{name, description, created_at}]}, newest first."""
    return await _read(evals.list_runs)


@router.get("/runs/{run_name}/")
async def run(run_name: str):
    """{run, summary: {cases, judges: {judge: {mean, scored}}}, cases: [{id, short, status,
    category, tester, language, persona, description, trace_id, session_id,
    judges: {judge: {score, reason, prompt_version}}}]}."""
    return await _read(evals.run_detail, run_name)


@router.get("/runs/{run_name}/cases/{case_id}/")
async def run_case(run_name: str, case_id: str):
    """{run, case, session_id, judges, turns: [{n, question, reference, reply, trace_id,
    tools: [{name, status, level, input, output}]}]}. A turn whose trace is not found has
    reply and trace_id null."""
    return await _read(evals.case_result, run_name, case_id)
