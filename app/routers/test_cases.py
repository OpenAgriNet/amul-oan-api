"""Dev-only test case API for the amul-ui test case screen (#487, #517, #488).

Mounted only when TEST_CASES_ROUTE_ENABLED is on (main.py). POST / keeps one case as
sent and labels a new one in the background. GET /options/ gives the screen its lists.
GET / lists the cases as Langfuse keeps them, with phone and Aadhaar numbers cut and
farmer codes hidden. Any tester can edit a case (PUT /{id}/), archive it or restore it
(POST /{id}/archive/, /{id}/restore/); nothing is deleted.
Turn text never goes to the logs.
"""
import re
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import JSONResponse

from app.auth.jwt_auth import get_chat_user
from app.services import test_cases as cases
from helpers.utils import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/test-cases", tags=["test-cases"], dependencies=[Depends(get_chat_user)])


TESTERS = {tester["id"] for tester in cases.OPTIONS["testers"]}
NO_TESTER = "Choose your name in the Tester box at the top."


def _error(status_code: int, detail: str, loc: Optional[list] = None) -> JSONResponse:
    content = {"status": "error", "detail": detail}
    if loc is not None:  # where in the case, so the screen can mark the field
        content["errors"] = [{"loc": loc, "msg": detail}]
    return JSONResponse(status_code=status_code, content=content)


async def _body(request: Request) -> Any:
    try:
        return await request.json()
    except (ValueError, RecursionError):
        return None


def _strings(value: Any) -> bool:
    return isinstance(value, list) and len(value) <= 50 and all(isinstance(v, str) and len(v) <= 100 for v in value)


def _edit_problem(body: dict) -> Optional[str]:
    """What is wrong with an edit's fields, or None."""
    if body.get("by") not in TESTERS:
        return NO_TESTER
    if not isinstance(body.get("base"), str):
        return "Reload the dataset and edit again."
    turns = body.get("turns")
    if "turns" in body and not (isinstance(turns, list) and 0 < len(turns) <= 200 and all(
        isinstance(t, dict) and t.get("role") in ("user", "assistant") and isinstance(t.get("content"), str)
        and t["content"].strip() and (t.get("from") is None or type(t.get("from")) is int) for t in turns
    )):
        return "Each turn needs a role, a farmer question or a bot answer, and some text."
    if any(key in body and not isinstance(body[key], str) for key in ("description", "other_topic")):
        return "The description and topic must be text."
    if any(key in body and not _strings(body[key]) for key in ("case_types", "tags")):
        return "Case types and tags must be lists of ids."
    if "language" in body and not (isinstance(body["language"], str) and re.fullmatch(r"[a-z]{2,3}", body["language"])):
        return "Pick a language."
    if "persona" in body and body["persona"] not in ("farmer", "doctor"):
        return "Pick a persona."
    return None


@router.post("/", status_code=202)
async def submit_test_case(request: Request, background: BackgroundTasks):
    """Keep one case as sent. 400 not a JSON object, 422 no turns, 503 no store."""
    body = await _body(request)
    if not isinstance(body, dict):
        return _error(400, "Payload must be a JSON object")
    turns = body.get("turns")
    if not isinstance(turns, list) or not turns:
        return _error(422, "Add at least one turn.")
    store = cases.store()
    if store is None:
        return _error(503, "Test case store is not configured")
    try:
        item_id = cases.case_id(body)
    except (ValueError, RecursionError):  # NaN, Infinity or a lone surrogate
        return _error(400, "Invalid JSON payload")
    metadata = {"received_at": datetime.now(timezone.utc).isoformat()}
    try:
        # The id comes from the body, so a case sent again is stored already: it keeps its
        # label, time and status.
        new = await cases.get_item(store[0], item_id) is None
        if new:
            await cases.save_case(*store, item_id, input=body, metadata=metadata)
    except Exception as exc:
        logger.error("submit_test_case store_failed id=%s error=%s", item_id, type(exc).__name__)
        return _error(503, "Test case store is unavailable")
    source = body.get("source") if body.get("source") in ("chat", "manual", "bulk") else "other"
    logger.info("submit_test_case stored id=%s new=%s source=%s turns=%s", item_id, new, source, len(turns))
    if new and cases.labeller_on():
        background.add_task(cases.label_case, *store, item_id, body, metadata)
    return {"id": item_id, "status": "received"}


@router.get("/options/")
async def case_options():
    """Testers, case types and tags for the screen, plus the labeller's answer types. The
    tags are also its categories, less any marked "category": false."""
    return cases.OPTIONS


@router.get("/")
async def list_test_cases():
    """Every case that isn't archived, newest first, as Langfuse keeps it: {id, status,
    updated_at, input, metadata}. metadata.received_at is when it came in, metadata.label its
    category and answer type once it is labelled, and metadata.history its edits, archives and
    restores. An edit sends updated_at back as base."""
    store = cases.store()
    if store is None:
        return _error(503, "Test case store is not configured")
    try:
        items = await cases.list_items(*store)
    except Exception as exc:
        logger.error("list_test_cases store_failed error=%s", type(exc).__name__)
        return _error(503, "Test case store is unavailable")
    shown = [{
        "id": item.id,
        "status": getattr(item.status, "value", item.status),
        "updated_at": cases.stamp(item),
        "input": cases.mask(item.input),
        "metadata": cases.mask(item.metadata),
    } for item in items]
    # JSONResponse uses the C encoder, so a deeply nested case can't break the list.
    return JSONResponse({"items": shown})


@router.put("/{case_id}/")
async def edit_test_case(case_id: str, request: Request):
    """Body: by (a tester id), base (the case's updated_at from the list), and the fields to
    change: description, case_types, tags, other_topic, language, persona and turns
    [{role, content, from}], where from is the turn's index in the listed case. The text comes
    from the masked list, so hidden numbers and codes are put back. 409 when the case changed
    since it was listed or is archived, 422 for a field the screen should fix."""
    body = await _body(request)
    if not isinstance(body, dict):
        return _error(400, "Payload must be a JSON object")
    problem = _edit_problem(body)
    if problem:
        return _error(422, problem)
    store = cases.store()
    if store is None:
        return _error(503, "Test case store is not configured")
    try:
        async with cases.writing(case_id):  # the copy checked against base is the one written over
            item = await cases.get_item(store[0], case_id)
            if item is None:
                return _error(404, "No such test case")
            if item.status == "ARCHIVED":
                return _error(409, "This test case is archived. Restore it first.")
            if body["base"] != cases.stamp(item):
                return _error(409, "Someone changed this test case since you opened it. "
                                   "Reload the dataset and edit again.")
            try:
                edited = cases.edited_input(item.input if isinstance(item.input, dict) else {}, body)
            except cases.HiddenValue as exc:
                mark, where = exc.args
                place = f"Turn {where[1] + 1}" if where[0] == "turns" else f"The {where[0].replace('_', ' ')}"
                return _error(422, f"{place} has {mark}, which stands for two different values in this test case. "
                                   "Write the number or code out in full.", list(where))
            history = cases.with_history(item.metadata, "edited", body["by"])
            await cases.rewrite(*store, item, input=edited, metadata=history)
    except Exception as exc:
        logger.error("edit_test_case store_failed id=%s error=%s", case_id, type(exc).__name__)
        return _error(503, "Test case store is unavailable")
    logger.info("edit_test_case edited id=%s by=%s turns=%s", case_id, body["by"], len(edited.get("turns") or []))
    return {"id": case_id, "status": "edited"}


async def _set_status(case_id: str, request: Request, status: str, action: str):
    body = await _body(request)
    if not isinstance(body, dict):
        return _error(400, "Payload must be a JSON object")
    if body.get("by") not in TESTERS:
        return _error(422, NO_TESTER)
    store = cases.store()
    if store is None:
        return _error(503, "Test case store is not configured")
    try:
        async with cases.writing(case_id):
            item = await cases.get_item(store[0], case_id)
            if item is None:
                return _error(404, "No such test case")
            if item.status != status:
                history = cases.with_history(item.metadata, action, body["by"])
                await cases.rewrite(*store, item, status=status, metadata=history)
    except Exception as exc:
        logger.error("%s_test_case store_failed id=%s error=%s", action, case_id, type(exc).__name__)
        return _error(503, "Test case store is unavailable")
    logger.info("%s_test_case id=%s by=%s", action, case_id, body["by"])
    return {"id": case_id, "status": action}


@router.post("/{case_id}/archive/")
async def archive_test_case(case_id: str, request: Request):
    """Body {by}. Takes the case off the list; it stays in Langfuse and can be restored."""
    return await _set_status(case_id, request, "ARCHIVED", "archived")


@router.post("/{case_id}/restore/")
async def restore_test_case(case_id: str, request: Request):
    """Body {by}. Puts an archived case back on the list. Langfuse lists no archived items, so
    the screen offers this right after an archive (Undo); later, the id is enough."""
    return await _set_status(case_id, request, "ACTIVE", "restored")
