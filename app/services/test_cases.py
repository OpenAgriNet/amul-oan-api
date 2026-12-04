"""Test cases from the amul-ui test case screen, kept in a Langfuse dataset (#487, #517, #488).

The dataset is the data model. Each case is one item: ``input`` is the body exactly
as the screen sent it, ``metadata.received_at`` is when it came in (Langfuse moves
``createdAt`` on every write), and ``metadata.label`` is its label once the labeller has
run. Archiving an item takes it off the list. Any tester can edit, archive or restore a case
from the screen; the id stays, and ``metadata.history`` notes who did what and when.

The labeller gives each new case a category and an answer type with Gemma 4 through
LiteLLM, reached the way oan-evaluation's judge reaches it: SCENARIO_GEMMA_BASE_URL,
LITELLM_API_KEY and SCENARIO_GEMMA_MODEL. It is off while the first two are unset.
Testers, case types, tags and answer types are in assets/test_case_options.json. The tags
are the bot's features: a tester picks any as hints, and the category is the one feature
the labeller files the case under.
"""
import asyncio
import contextlib
import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

from app.config import settings
from app.observability import get_langfuse_client
from helpers.utils import get_logger

logger = get_logger(__name__)

_OPTIONS_FILE = Path(__file__).resolve().parents[2] / "assets" / "test_case_options.json"
OPTIONS = json.loads(_OPTIONS_FILE.read_text(encoding="utf-8"))
# A case can be filed under any tag the options file doesn't mark "category": false.
CATEGORIES = [tag for tag in OPTIONS["tags"] if tag.get("category", True)]

# Same namespace as before, so a case sent again keeps its id.
_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "amul-oan-api/test-cases")
# Phone and Aadhaar numbers: a run of 7+ digits, or 2-4 groups of 10-13 digits in all.
# Dates, amounts and cycles like 2025-26 stay.
_LONG_NUMBER = re.compile(r"(?<!\d)\+?(?:\d{7,}|(?=(?:\d[ -]?){9,12}\d(?!\d))\d{2,6}(?:[ -]\d{2,6}){1,3})(?!\d)")
# Farmer, member, society and union codes and OTPs are short, so only the word in front
# gives them away: "farmer code 1234", "society code: NA4192", "OTP is 4821", "સભાસદ કોડ ૧૨૩૪".
# The code needs a digit; both parts are bounded so a long run of "-" can't make it slow.
_CODE = re.compile(
    r"(?i)((?:\b(?:otp\b|code\b|(?:farmer|member)\s+(?:id\b|number\b|no\b\.?))|કોડ|ઓટીપી|સભાસદ\s+નંબર|कोड|ओटीपी)"
    r"(?:\s*(?:is|no\.?|number|[:#=-])){0,3}\s*)"
    r"((?:[A-Za-z/-]|\d){0,32}\d(?:[A-Za-z/-]|\d){0,32})"
)
# Trace and session ids: 32 hex characters, or a UUID. Masking leaves them as they are.
_ID = re.compile(r"[0-9a-f]{32}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_dataset_ready = False

_PROMPT = """You label one test case of Amul's chatbot for dairy farmers in Gujarat. AI here means artificial insemination.
Reply with one JSON object and nothing else:
{{"category": "...", "answer_type": "..."}}

category: the one feature the case tests. It is one of these ids and nothing else:
{categories}
A long chat can touch several features. Its category is the feature the case was written for, not the one its last message is about. The tester's tags name the features the tester thinks it covers: if any of them fits the chat, the category is one of those. With several that fit, it is the one most of the farmer's messages are about, or the first of them in the tester's list when the chat is spread evenly. Take a feature the tester didn't tag only when none of the tags fits or there are none; it is then the feature most of the farmer's messages are about. A tester's tag that isn't in the list above is not a category.

answer_type: what the bot should do after the farmer's last message. It is one of these and nothing else:
{answer_types}
- ask:<what it should ask for>: it asks the farmer for something first, like ask:species, or ask:clarify when it can't tell what the farmer means.

The farmer's last message is the last one that asks or tells the bot something: a thank you or ok at the end doesn't count.
The only thing the bot can book is an AI call. For that it needs the animal (cow or buffalo) and the technician: it asks for whichever the farmer hasn't given, ask:species first, then ask:technician, and books once it has both. In an AI booking chat, a reply like "the first one" or "the second one" picks one of the technicians the bot listed. For an AI call it never asks for a date, a time or an animal number. If the case shows booking isn't open to the farmer (the union doesn't allow it, there's no technician, or no farmer profile), it's say_unavailable.
The bot can't book a vet or doctor visit for an animal, or a health call: that is not an AI booking. The answer_type of a case that asks for one is vet, even if it asks about other things too.
If the hints say persona: doctor, the user is a vet, not a farmer. That bot only answers from its documents: it books nothing and doesn't tell them to see a vet.

Phone and Aadhaar numbers in the text are cut to their last 4 digits, like ******1234, and farmer codes and OTPs show as [code].
The hints come from the tester and may be wrong.

{case}"""


def store() -> Optional[tuple[Any, str]]:
    """The Langfuse client and dataset name, or None while either is missing."""
    client, name = get_langfuse_client(), (settings.test_cases_raw_dataset or "").strip()
    if client is None or not name:
        logger.warning("test_cases no_store: set TEST_CASES_RAW_DATASET and the LANGFUSE_* keys")
        return None
    return client, name


def case_id(body: dict) -> str:
    """The same body always gets the same id. Raises ValueError for NaN or a lone surrogate."""
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return str(uuid.uuid5(_ID_NAMESPACE, f"{(settings.test_cases_raw_dataset or '').strip()}:{digest}"))


def _redis() -> Any:
    from app.core.cache import redis_client
    return redis_client


@contextlib.asynccontextmanager
async def writing(item_id: str):
    """One write at a time to a stored case, across the app's workers (dev runs two). An edit,
    archive or restore, and the labeller's label, each read the case, check it and write it back
    whole, so two at once would lose one. The lock is a Redis key that lapses after 30 s, so a
    crash can't keep it; TimeoutError when the case stays busy for 10 s."""
    from app.core.cache import build_cache_key
    client, key, token = _redis(), build_cache_key(item_id, "test_case_write"), uuid.uuid4().hex
    for _ in range(100):
        if await client.set(key, token, ex=30, nx=True):
            break
        await asyncio.sleep(0.1)
    else:
        raise TimeoutError(f"test case {item_id} stayed busy")
    try:
        yield
    finally:
        # Only this holder's key: one that lapsed and was taken since stays with its new holder.
        await client.eval("if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) end "
                          "return 0", 1, key, token)


async def get_item(client: Any, item_id: str) -> Any:
    """The item as stored now, or None when there is none."""
    try:
        return await client.async_api.dataset_items.get(item_id)
    except Exception as exc:
        if getattr(exc, "status_code", None) == 404:
            return None
        raise


async def save_case(client: Any, name: str, item_id: str, **fields: Any) -> None:
    """Write one item. A new id makes a new item; on an existing one, Langfuse keeps every
    field that isn't sent (input, metadata, status, expected output)."""
    global _dataset_ready
    try:
        if not _dataset_ready:
            # Creating a dataset upserts on its name.
            await client.async_api.datasets.create(name=name, description="Test cases from the dev test case screen.")
            _dataset_ready = True
        await client.async_api.dataset_items.create(dataset_name=name, id=item_id, **fields)
    except Exception:
        _dataset_ready = False  # the dataset may have been deleted in Langfuse
        raise


def received_at(item: Any) -> str:
    """When the case came in, or createdAt for an item made by hand in Langfuse."""
    value = item.metadata.get("received_at") if isinstance(item.metadata, dict) else None
    return value if isinstance(value, str) else (item.created_at.isoformat() if item.created_at else "")


async def list_items(client: Any, name: str) -> list:
    """Every item that isn't archived, newest first."""
    # One snapshot: Langfuse pages by version time, so a write between two pages would
    # show a case twice and leave another out.
    version, page, items = datetime.now(timezone.utc), 1, []
    try:
        while True:
            batch = await client.async_api.dataset_items.list(dataset_name=name, version=version, page=page, limit=100)
            items += batch.data
            if page >= batch.meta.total_pages:
                break
            page += 1
    except Exception as exc:
        if getattr(exc, "status_code", None) == 404:  # nothing was sent yet
            return []
        raise
    items = [item for item in items if item.status != "ARCHIVED" and isinstance(item.input, dict)]
    return sorted(items, key=received_at, reverse=True)


def mask(value: Any) -> Any:
    """A copy of a JSON value with phone and Aadhaar numbers cut to their last 4 digits,
    and farmer, member, society and union codes and OTPs replaced by [code].
    It walks the value in a loop, not by recursion, so no case is nested too deep for it."""
    top = [value]
    todo = [(top, 0)]
    while todo:
        parent, key = todo.pop()
        node = parent[key]
        if isinstance(node, str):
            if not _ID.fullmatch(node):
                node = _CODE.sub(lambda m: m.group(1) + "[code]", node)
                parent[key] = _LONG_NUMBER.sub(lambda m: "******" + re.sub(r"\D", "", m.group())[-4:], node)
        elif isinstance(node, (list, dict)):
            parent[key] = node = node.copy()
            todo.extend((node, k) for k in (range(len(node)) if isinstance(node, list) else node))
    return top[0]


# The marks mask() leaves in place of a number or a code.
_HIDDEN = re.compile(r"\*{6}\d{4}|\[code\]")
_HISTORY = 50  # the last edits, archives and restores kept with a case


class HiddenValue(ValueError):
    """An edit has a ******1234 or [code] that stands for two different values in the case.
    args: the mark, then where it is, like ("turns", 2, "content")."""


def _strings(value: Any) -> list:
    found, todo = [], [value]
    while todo:
        node = todo.pop()
        if isinstance(node, str):
            found.append(node)
        elif isinstance(node, dict):
            todo.extend(node.values())
        elif isinstance(node, list):
            todo.extend(node)
    return found


def _hidden(texts: list) -> dict:
    """For each mark mask() would put in these texts, the values it would hide."""
    hidden: dict = {}
    for text in texts:
        if _ID.fullmatch(text):
            continue
        for match in _CODE.finditer(text):
            hidden.setdefault("[code]", set()).add(match.group(2))
        for match in _LONG_NUMBER.finditer(_CODE.sub(lambda m: m.group(1) + "[code]", text)):
            hidden.setdefault("******" + re.sub(r"\D", "", match.group())[-4:], set()).add(match.group())
    return hidden


def _unmask(sent: str, before: Any, hidden: dict) -> str:
    """Text a tester edited in the masked list, with what the mask hid put back. Text left as
    it was stays as stored. In changed text each mark gets the one value it hid in this field,
    else in the case, and a mark that hid nothing was typed that way and stays."""
    if isinstance(before, str) and sent.strip() == mask(before).strip():
        return before
    here = _hidden([before]) if isinstance(before, str) else {}

    def put_back(match: re.Match) -> str:
        values = here.get(match.group()) or hidden.get(match.group())
        if not values:
            return match.group()
        if len(values) > 1:
            raise HiddenValue(match.group())
        return next(iter(values))

    return _HIDDEN.sub(put_back, sent)


def edited_input(stored: dict, edit: dict) -> dict:
    """The case after an edit made on the masked list. What the edit leaves out stays as stored,
    and so does what the screen doesn't edit: source, tester, chat, trace ids, original answers.
    A turn with "from" (its index in the stored turns, same role) keeps the rest of that turn.
    Raises HiddenValue."""
    hidden = _hidden(_strings(stored))
    case = dict(stored)

    def text(sent: str, before: Any, *where: Any) -> str:
        try:
            return _unmask(sent, before, hidden)
        except HiddenValue as exc:
            raise HiddenValue(exc.args[0], where) from None

    for key in ("case_types", "tags", "language", "persona"):
        if key in edit:
            case[key] = edit[key]
    if "description" in edit:
        case["description"] = text(edit["description"], stored.get("description"), "description")
    if edit.get("other_topic"):
        case["other_topic"] = text(edit["other_topic"], stored.get("other_topic"), "other_topic")
    elif "other_topic" in edit:
        case.pop("other_topic", None)
    if "turns" in edit:
        old = stored.get("turns") if isinstance(stored.get("turns"), list) else []
        turns = []
        for n, turn in enumerate(edit["turns"]):
            at = turn.get("from")
            source = old[at] if isinstance(at, int) and 0 <= at < len(old) and isinstance(old[at], dict) else {}
            source = source if source.get("role") == turn["role"] else {}
            content = text(turn["content"], source.get("content"), "turns", n, "content")
            kept = {**source, "role": turn["role"], "content": content}
            # A chat turn changed for the first time keeps what it said, as one changed before
            # the case was sent does.
            if (stored.get("source") == "chat" and source and "original_content" not in source
                    and content != source.get("content")):
                kept["original_content"] = source.get("content")
            turns.append(kept)
        case["turns"] = turns
    return case


def with_history(metadata: Any, action: str, by: str) -> dict:
    """The case's metadata with one more line of history: what was done, by which tester, when."""
    meta = dict(metadata) if isinstance(metadata, dict) else {}
    past = meta.get("history") if isinstance(meta.get("history"), list) else []
    entry = {"action": action, "by": by, "at": datetime.now(timezone.utc).isoformat()}
    meta["history"] = [*past, entry][-_HISTORY:]
    return meta


def stamp(item: Any) -> str:
    """When the item was last written: an edit made on an older copy is refused."""
    at = getattr(item, "updated_at", None)
    return at.isoformat() if at else ""


async def rewrite(client: Any, name: str, item: Any, **changes: Any) -> None:
    """Write a stored item again with these changes, sending each field so none is lost."""
    fields = {"input": item.input, "metadata": item.metadata, "status": item.status}
    if getattr(item, "expected_output", None) is not None:
        fields["expected_output"] = item.expected_output
    await save_case(client, name, item.id, **{**fields, **changes})


def labeller_on() -> bool:
    return bool(os.environ.get("SCENARIO_GEMMA_BASE_URL") and os.environ.get("LITELLM_API_KEY"))


def _text(value: Any) -> str:
    return mask(value)[:4000] if isinstance(value, str) else ""


def build_prompt(body: dict) -> str:
    hints = []
    for key in ("tags", "case_types", "persona", "language", "other_topic"):
        value = body.get(key)
        value = ", ".join(map(_text, value[:20])) if isinstance(value, list) else _text(value)
        if value:
            hints.append(f"{key}: {value}")
    lines = [f"Hints: {'; '.join(hints)}"] if hints else []
    if _text(body.get("description")):
        lines.append(f"What the tester says the case checks: {_text(body.get('description'))}")
    lines.append("Conversation:")
    for turn in (body.get("turns") if isinstance(body.get("turns"), list) else [])[-40:]:
        if not isinstance(turn, dict) or turn.get("role") not in ("user", "assistant"):
            continue
        line = ("Farmer: " if turn["role"] == "user" else "Bot: ") + _text(turn.get("content"))
        if _text(turn.get("original_content")):
            first = "the farmer first wrote" if turn["role"] == "user" else "the bot first said"
            line += f" [the tester corrected this; {first}: {_text(turn.get('original_content'))}]"
        lines.append(line)
    listed = {
        key: "\n".join(f"- {o['id']}: {o['hint']}" for o in options)
        for key, options in (("categories", CATEGORIES), ("answer_types", OPTIONS["answer_types"]))
    }
    return _PROMPT.format(**listed, case="\n".join(lines))


def parse_label(reply: Any) -> Optional[dict]:
    """The model's reply as {category, answer_type}, or None when it isn't a usable label."""
    if not isinstance(reply, str):
        return None
    try:
        data = json.loads(reply[reply.find("{") : reply.rfind("}") + 1])
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    category, answer_type = (
        str(data.get(key, "")).strip().lower().replace("-", "_") for key in ("category", "answer_type")
    )
    known_types = {o["id"] for o in OPTIONS["answer_types"]}
    if category in {o["id"] for o in CATEGORIES} and (
        answer_type in known_types or re.fullmatch(r"ask:[a-z_]{1,30}", answer_type)
    ):
        return {"category": category, "answer_type": answer_type}
    return None


def _model() -> str:
    return (os.environ.get("SCENARIO_GEMMA_MODEL") or "gemma-4-31b-it").removeprefix("openai/")


async def _complete(prompt: str, role: str = "user", json_mode: bool = True, max_tokens: Optional[int] = None) -> Any:
    """Gemma's reply to one prompt, at temperature 0. The run judges (services/evals.py) send
    theirs as a system message without JSON mode, with 512 tokens, as the weekly run does."""
    url = os.environ["SCENARIO_GEMMA_BASE_URL"].rstrip("/") + "/chat/completions"
    body = {"model": _model(), "temperature": 0, "messages": [{"role": role, "content": prompt}]}
    if max_tokens:
        body["max_tokens"] = max_tokens
    headers = {"Authorization": f"Bearer {os.environ['LITELLM_API_KEY']}"}
    async with httpx.AsyncClient(timeout=120) as http:
        if not json_mode:
            reply = await http.post(url, json=body, headers=headers)
        else:
            reply = await http.post(url, json={**body, "response_format": {"type": "json_object"}}, headers=headers)
            if reply.status_code == 400:  # the proxy may refuse JSON mode
                reply = await http.post(url, json=body, headers=headers)
        reply.raise_for_status()
        return reply.json()["choices"][0]["message"]["content"]


async def label_case(client: Any, name: str, item_id: str, body: dict, metadata: dict) -> None:
    """Label one new case and keep the label with it. Never raises: labelling is extra."""
    try:
        label = parse_label(await _complete(build_prompt(body)))
        if label is None:
            logger.warning("test_case_label failed id=%s reason=bad_reply", item_id)
            return
        label.update(model=_model(), labelled_at=datetime.now(timezone.utc).isoformat())
        async with writing(item_id):
            # The case may have been edited or archived while the model ran: the label joins its
            # metadata as stored now. Only metadata is sent, so Langfuse keeps the rest.
            item = await get_item(client, item_id)
            if item is None:
                return
            stored = item.metadata if isinstance(item.metadata, dict) else metadata
            await save_case(client, name, item_id, metadata={**stored, "label": label})
        logger.info(
            "test_case_label saved id=%s category=%s answer_type=%s", item_id, label["category"], label["answer_type"]
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("test_case_label failed id=%s error=%s", item_id, type(exc).__name__)
