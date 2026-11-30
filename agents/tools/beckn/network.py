"""
Beckn network client for the agent tools.

The vet-KB search, union-scheme, Vistaar, and booking tools use these Beckn
adapters. This module formats `on_search` and `on_confirm` payloads into stable
agent-facing contracts.

Topology (all reachable over HTTP):
  - discovery  → seeker BAP  {AMUL_NETWORK_URL}/search  (sync aggregation,
                 scoped by a `legs` filter so a vet query hits only the vet leg)
  - private operations and booking → ONIX BAP caller → directed BPP

The seeker returns `{ results: { <leg>: on_search|null }, traces, errors }`.
Leg names: advisory:amul-vet → "amulvet", schemes:amul-union → "amulschemes".

One seeker request carries ONE query string for every leg it fans out to (see
`seeker.js`: `input.query` is built once and passed to each `callOne`). The legs
do not share a query vocabulary — `amulschemes` does free-text title matching
while the Bharat Vistaar BPP matches exact scheme codes and nothing else — so
scheme discovery issues one concurrent request PER query instead. Same wall
time, different words down each leg.
"""
import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any, Optional

import httpx

from app import log_context

from agents.crop_protection import mentions_banned_pesticide
from agents.tools.telemetry import report_tool
from agents.tools.models.union import UNION_NAME_ALIASES, UnionName
from agents.tools.scheme_codes import resolve_scheme_code
from app.config import settings
from helpers.utils import get_logger

logger = get_logger(__name__)

VET_LEG = "amulvet"
SCHEMES_LEG = "amulschemes"
# Bharat Vistaar government schemes (KCC etc.). Use the same configured leg as
# the dedicated Vistaar tools: dev and production intentionally route through
# different seeker legs, and hard-coding the legacy MOA leg sends production
# scheme discovery back to the playground sandbox.
VISTAAR_LEG = settings.vistaar_leg


def _providers(on_search: Any) -> list[dict]:
    """Extract providers[] from a Beckn on_search body (handles both
    `catalog.providers` and the 1.x `catalog.bpp/providers`)."""
    catalog = (on_search or {}).get("message", {}).get("catalog", {}) if isinstance(on_search, dict) else {}
    return catalog.get("providers") or catalog.get("bpp/providers") or []


def _items(on_search: Any) -> list[dict]:
    return [it for prov in _providers(on_search) for it in prov.get("items", [])]


def _tag_map(item: dict) -> dict[str, str]:
    """Read canonical Beckn TagGroups and legacy flat tags during cutover."""
    out: dict[str, str] = {}
    for t in item.get("tags", []) or []:
        if "code" in t and "value" in t:
            out[t["code"]] = t["value"]
        descriptor = t.get("descriptor") or {}
        if descriptor.get("code") and "value" in t:
            out[descriptor["code"]] = t["value"]
        for member in t.get("list", []) or []:
            code = member.get("code") or (member.get("descriptor") or {}).get("code")
            if code and "value" in member:
                out[code] = member["value"]
    return out


async def _seeker_search(query: str, leg: str, user_id: Optional[str] = None) -> Any:
    """POST the seeker BAP, scoped to a single leg; return that leg's on_search."""
    return (await _seeker_search_legs(query, [leg], user_id))[0].get(leg)


async def _seeker_search_legs(
    query: str,
    legs: list[str],
    user_id: Optional[str] = None,
    intent: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """POST the seeker BAP for one or more legs sharing ONE query string.

    Returns `(results, errors)` — both keyed by leg. The seeker only includes
    `errors` when a leg actually failed, and a failed leg's `results` entry is
    null, which is indistinguishable from an empty catalogue unless you read
    `errors`. Callers that ignore the second element will report a dead leg as
    "nothing found"; that is the bug that hid the `moa` timeout flap.
    """
    url = f"{settings.amul_network_url.rstrip('/')}/search"
    payload: dict[str, Any] = {"query": query, "legs": legs}
    if user_id:
        payload["user_id"] = user_id
    if intent:
        payload["intent"] = intent
    async with httpx.AsyncClient(timeout=settings.amul_network_timeout_s, event_hooks={"request": [log_context.httpx_request_hook]}) as client:
        r = await client.post(url, json=payload)
        r.raise_for_status()
        data = r.json()
    return (data.get("results") or {}), (data.get("errors") or {})


async def _seeker_search_per_leg(
    queries: dict[str, str],
    user_id: Optional[str] = None,
    intents: Optional[dict[str, dict[str, Any]]] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Search several legs, each with its OWN query string.

    The seeker has no per-leg query field, so this is one concurrent request per
    leg rather than one fan-out request. Wall time is unchanged (they run under
    a single `asyncio.gather`); what changes is that each leg finally receives
    words it can match. A leg whose request raises is reported in `errors`
    rather than taking the whole tool down — a dead central leg must not cost
    the farmer their union schemes.
    """
    legs = list(queries)
    outcomes = await asyncio.gather(
        *(
            _seeker_search_legs(
                queries[leg],
                [leg],
                user_id,
                (intents or {}).get(leg),
            )
            for leg in legs
        ),
        return_exceptions=True,
    )
    results: dict[str, Any] = {}
    errors: dict[str, Any] = {}
    for leg, outcome in zip(legs, outcomes):
        if isinstance(outcome, BaseException):
            logger.warning("seeker leg=%s request failed: %r", leg, outcome)
            errors[leg] = str(outcome) or outcome.__class__.__name__
            continue
        leg_results, leg_errors = outcome
        results[leg] = leg_results.get(leg)
        if leg_errors.get(leg):
            errors[leg] = leg_errors[leg]
    return results, errors


async def network_search_documents(query: str, top_k: int = 12) -> str:
    """Vet-KB discovery via the network (advisory:amul-vet). Formats items the
    same way the direct Marqo tool does: numbered snippets with source."""
    top_k = max(1, min(top_k, 20))
    results, errors = await _seeker_search_per_leg({VET_LEG: query})
    result = results.get(VET_LEG)
    if errors.get(VET_LEG) or not isinstance(result, dict) or result.get("error"):
        # Same distinction as everywhere else: a dead leg is not an empty KB.
        logger.warning("network vet search leg failed error=%s", errors.get(VET_LEG))
        report_tool("unavailable", f"vet document leg failed: {errors.get(VET_LEG)}")
        return "The document search is temporarily unavailable. Please try again shortly."
    lines: list[str] = []
    for it in _items(result):
        d = it.get("descriptor", {})
        tags = _tag_map(it)
        text = d.get("long_desc") or d.get("short_desc") or d.get("name", "")
        src = tags.get("source", "")
        snippet = f"{d.get('name', 'Document')}\n{text}" + (f"\n(source: {src})" if src else "")
        if mentions_banned_pesticide(snippet):
            continue
        lines.append(f"{len(lines) + 1}. {snippet}")
        if len(lines) == top_k:
            break
    if not lines:
        logger.info("network vet search returned no relevant items query_chars=%s", len(query or ""))
        report_tool("no_result", "no documents returned")
        return "No relevant documents were found on the network for this query."
    return "\n\n".join(lines)


async def discover_union_schemes(query: str, union: Optional[str] = None) -> tuple[list[dict], list[str]]:
    """Scheme discovery via the network — Amul union schemes (schemes:amul-union)
    AND Bharat Vistaar central schemes (via the configured Vistaar leg), merged so the farmer
    sees both in one answer.

    Each leg gets its OWN query. The union leg takes the farmer's free text (it
    matches scheme titles); the BV leg takes a resolved scheme CODE, because its
    BPP matches nothing else — measured on dev, `query="schemes"` returns 15
    union items and 0 central, while `query="kcc"` returns 0 union and 1
    central. One shared string could never have produced both, which is why this
    tool returned zero `bharat-vistaar` records every time.

    When no code resolves the farmer is not asking about a central scheme, so
    the BV leg is SKIPPED rather than sent a word that always returns nothing —
    saving a guaranteed-empty ~2.2s round trip.
    """
    union_query = (query or "").strip() or "schemes"
    scheme_code = resolve_scheme_code(query)
    queries = {SCHEMES_LEG: union_query}
    intents: dict[str, dict[str, Any]] = {}
    if union:
        normalized_union = union.strip().lower()
        intents[SCHEMES_LEG] = {
            "provider": {"id": f"{normalized_union}-union"},
            "item": {"descriptor": {"name": union_query}},
            "tags": [
                {
                    "descriptor": {"code": "filter"},
                    "list": [
                        {
                            "descriptor": {"code": "union"},
                            "value": normalized_union,
                        }
                    ],
                }
            ],
        }
    if scheme_code:
        queries[VISTAAR_LEG] = scheme_code
    logger.info(
        "network scheme discovery union_query=%r vistaar_code=%s legs=%s",
        union_query, scheme_code, list(queries),
    )
    results, errors = await _seeker_search_per_leg(queries, intents=intents)

    def _leg_failed(leg: str) -> bool:
        """A leg failed if the seeker said so, or if it answered with no
        on_search body at all. Only a leg we never asked for is 'not failed'."""
        if leg not in queries:
            return False
        result = results.get(leg)
        return (
            bool(errors.get(leg))
            or not isinstance(result, dict)
            or bool(result.get("error"))
        )

    union_failed = _leg_failed(SCHEMES_LEG)
    vistaar_failed = _leg_failed(VISTAAR_LEG)

    out = []
    for leg, source in ((SCHEMES_LEG, "amul-union"), (VISTAAR_LEG, "bharat-vistaar")):
        for provider in _providers(results.get(leg)):
            for item in provider.get("items", []):
                tags, descriptor = _tag_map(item), item.get("descriptor", {})
                if leg == SCHEMES_LEG and union and tags.get("union", "").lower() != union.strip().lower():
                    continue
                record = dict(scheme_title=descriptor.get("name"),
                    description=descriptor.get("long_desc") or descriptor.get("short_desc"),
                    category=tags.get("category"), source=tags.get("source"), source_network=source,
                    provider_id=provider.get("id"), item_id=item.get("id"))
                if leg == SCHEMES_LEG:
                    record["union"] = tags.get("union")
                out.append(record)
    # A leg that FAILED must never be reported as a leg that found nothing.
    # These two sentences are the whole point of reading `errors`.
    unavailable = [
        name
        for name, failed in (
            ("Amul union schemes", union_failed),
            ("central government schemes", vistaar_failed),
        )
        if failed
    ]
    return out, unavailable


async def network_union_schemes(query: str, union: Optional[str] = None) -> str:
    """Legacy text view of the structured union/central discovery result."""
    out, unavailable = await discover_union_schemes(query, union)
    out = [{k: v for k, v in item.items() if k not in ("provider_id", "item_id")} for item in out]
    if not out:
        if unavailable:
            report_tool("unavailable", "scheme legs failed: " + " and ".join(unavailable))
            return (
                "Scheme information ("
                + " and ".join(unavailable)
                + ") is temporarily unavailable. Please try again shortly."
            )
        report_tool("no_result", "no scheme data returned")
        return "No scheme data was found on the network for this query."
    out, notes = _fit_scheme_records(
        [item for item in out if item["source_network"] == "amul-union"],
        [item for item in out if item["source_network"] == "bharat-vistaar"],
        query,
    )
    payload = json.dumps(out, ensure_ascii=False)
    if notes:
        payload += "\n\nNOTE: " + " ".join(notes)
    if unavailable:
        payload += (
            "\n\nNOTE: " + " and ".join(unavailable) + " could not be reached for this "
            "query, so the list above may be incomplete. Tell the farmer that part is "
            "temporarily unavailable — do NOT state that no such schemes exist."
        )
    return payload


# Scheme results go straight into the agent prompt. A Gujarati or generic query
# matched every record on the union leg and returned the whole catalogue
# (~210k chars), which overflowed Gemma's context (amul-oan-api#651). Results
# under the budget are returned unchanged; only larger ones are narrowed.
SCHEME_RESULT_MAX_CHARS = 12_000
SCHEME_SUMMARY_CHARS = 140
SCHEME_SHORT_SUMMARY_CHARS = 50
SCHEME_DESCRIPTION_MIN_CHARS = 500
# Words that do not name a scheme: generic words, union names (the result is
# already one union's), and their Gujarati forms.
_SCHEME_STOPWORDS = {
    "the", "for", "and", "what", "which", "about", "any", "all", "list", "details",
    "tell", "available", "scheme", "schemes", "yojana", "yojna", "yojanas", "milk",
    "dairy", "union", "amul", "producer", "producers", "farmer", "farmers",
    "benefit", "benefits", "cooperative", "society",
    *(u.value for u in UnionName),
    *UNION_NAME_ALIASES,
    "યોજના", "યોજનાઓ", "યોજનાની", "યોજનાનો", "યોજનાઓની", "યોજનાઓનો", "વિશે", "વિષે",
    "જણાવો", "કહો", "આપો", "માહિતી", "શું", "કઈ", "કયી", "મને", "મારે", "માટે",
    "બધી", "બધા", "કોઈ", "ડેરી", "દૂધ", "દુધ", "સંઘ", "મંડળી", "અમૂલ", "અમુલ",
    "બનાસ", "બનાસકાંઠા", "સાબર", "ખેડા", "સુમુલ", "પંચમહાલ", "બરોડા", "વડોદરા",
    "વલસાડ", "રાજકોટ", "ભાવનગર", "મહેસાણા", "દૂધસાગર", "સુરેન્દ્રનગર", "સુરસાગર",
    "જામનગર", "ગાંધીનગર", "ભરૂચ", "કચ્છ", "સરહદ", "બોટાદ", "જૂનાગઢ", "અમરેલી",
    "મોરબી", "પોરબંદર", "અમદાવાદ",
}


def _scheme_tokens(text: Any) -> set[str]:
    # \w alone splits Indic words at vowel signs, so Indic blocks are added.
    words = re.findall(r"[\w\u0900-\u0DFF]+", str(text or "").lower())
    return {w for w in words if len(w) > 2 and w not in _SCHEME_STOPWORDS}


def _token_hits(query: set[str], text: Any) -> int:
    """Query words found in text. English words also match on a 5-letter
    prefix (insurance / insured); Indic words match whole only."""
    words = _scheme_tokens(text)
    return sum(
        1 for q in query
        if q in words
        or (q.isascii() and len(q) >= 5 and any(w[:5] == q[:5] for w in words if len(w) >= 5))
    )


def _clip(text: Any, limit: int, marker: str = "… (truncated)") -> str | None:
    if text is None:
        return None
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + marker


def _scheme_size(records: list[dict]) -> int:
    return len(json.dumps(records, ensure_ascii=False, default=str))


def _shrink_descriptions(records: list[dict], budget: int) -> list[dict]:
    """Shorten descriptions evenly so the records fit budget (if they can)."""
    if _scheme_size(records) <= budget:
        return records
    described = [r for r in records if r.get("description")]
    bare = _scheme_size([{**r, "description": ""} if r.get("description") else r for r in records])
    share = max(SCHEME_DESCRIPTION_MIN_CHARS, (budget - bare) // max(1, len(described)) - 20)
    return [
        {**r, "description": _clip(r["description"], share)} if r.get("description") else r
        for r in records
    ]


def _fit_scheme_records(
    union_out: list[dict], vistaar_out: list[dict], query: str | None
) -> tuple[list[dict], list[str]]:
    """Central (Vistaar) records first, then union ones; at most
    SCHEME_RESULT_MAX_CHARS. Under the budget nothing is cut.

    Over it, central records keep their full text unless they alone exceed the
    budget: that leg is asked only for a resolved scheme code, so what it returns
    is the scheme asked about. Union schemes take what is left: narrowed to those
    the query names, else a list of names; shortened, then dropped.
    """
    if _scheme_size(vistaar_out + union_out) <= SCHEME_RESULT_MAX_CHARS:
        return vistaar_out + union_out, []

    central = _shrink_descriptions(vistaar_out, SCHEME_RESULT_MAX_CHARS)

    def fits(rows: list[dict]) -> bool:
        return _scheme_size(central + rows) <= SCHEME_RESULT_MAX_CHARS

    notes: list[str] = []
    q = _scheme_tokens(query)
    # A scheme_name that is a union title (ignoring case and spaces) asks for
    # that scheme: "Mineral Mixture 13" must not tie with "Mineral Mixture 12".
    asked = "".join(str(query or "").lower().split())
    exact = [r for r in union_out if asked and "".join(str(r.get("scheme_title") or "").lower().split()) == asked]
    matched: list[dict] = []
    if exact:
        matched = exact[:1]
    elif q and union_out:
        scored = [(_token_hits(q, r.get("scheme_title")), r) for r in union_out]
        best = max(s for s, _ in scored)
        # When the central leg answered, the question was about that scheme; a
        # word of it in a union scheme's text does not make that scheme relevant.
        if not best and not central:
            scored = [(_token_hits(q, r.get("description")), r) for r in union_out]
            best = max(s for s, _ in scored)
        if best:
            matched = [r for s, r in scored if s == best]

    if matched:
        rows = matched
        if len(matched) < len(union_out) and not exact:
            notes.append(
                f"Only the {len(matched)} union schemes that match the question are shown; "
                f"the union has {len(union_out) - len(matched)} other schemes. To list them, "
                "call get_union_scheme_data again without scheme_name."
            )
        if not fits(rows):
            budget = SCHEME_RESULT_MAX_CHARS - _scheme_size(central)
            rows = _shrink_descriptions(rows, budget)
    else:
        def short_list(summary_chars: int | None) -> list[dict]:
            return [
                {
                    "scheme_title": _clip(r.get("scheme_title"), 200, "…"),
                    **(
                        {"summary": _clip(r.get("description"), summary_chars, "…")}
                        if summary_chars else {}
                    ),
                    "category": r.get("category"),
                    "source_network": r.get("source_network"),
                }
                for r in union_out
            ]

        rows = short_list(SCHEME_SUMMARY_CHARS)
        for summary_chars in (SCHEME_SHORT_SUMMARY_CHARS, None):
            if fits(rows):
                break
            rows = short_list(summary_chars)

    dropped = 0
    while rows and not fits(rows):
        rows.pop()
        dropped += 1
    if matched:
        if dropped:
            notes.append(
                f"{dropped} more matching union schemes are not shown because the result was "
                "too long; if the farmer wants one of those, ask which scheme they mean."
            )
    elif union_out:
        listed = (
            f"the first {len(rows)} of the union's {len(union_out)} schemes"
            if dropped else f"the union's {len(union_out)} schemes"
        )
        notes.append(
            f"This is a list of {listed}, not their details."
            + (" None of their titles matched the scheme asked about." if q and not central else "")
            + (
                " The rest are not listed because the result was too long; if the farmer"
                " wants one of those, ask which scheme they mean."
                if dropped else ""
            )
            + " To give the details of one, call get_union_scheme_data again with"
            " scheme_name set to its scheme_title."
        )
    return central + rows, notes


@dataclass(frozen=True)
class NetworkBookingResult:
    """Outcome of a network booking confirm.

    The caller (agents/tools/ai_call.py) must know whether a booking actually
    happened — it releases its session reservation on failure and marks the
    session booked on success — so the outcome is structured rather than
    inferred from the message string.

    `ok=False` alone is not enough to justify releasing the reservation: a
    booking that did happen can still come back as a failure to us. Hence
    `authoritative_no_booking`, which is only true when the BPP told us in so
    many words that it did not book: a NACK, or an on_confirm error
    BOOKING_REJECTED (PashuGPT answered and refused). It defaults to False so
    that any new or sloppily-constructed failure result takes the safe branch —
    hold the reservation — rather than risking a second SMS to a real farmer.
    """
    ok: bool
    ticket: Optional[str]
    message: str
    authoritative_no_booking: bool = False


# The booking BPP's on_confirm error when PashuGPT answered and refused the
# booking (an HTTP 4xx, or a 2xx carrying `Error` and no ticket). Its message is
# PashuGPT's own reason when it gave one. Every other on_confirm error stays
# ambiguous: the visit may have been booked.
BOOKING_REJECTED = "BOOKING_REJECTED"
# A reason is passed to the farmer only if it is short plain words: no digits,
# colons, slashes or underscores, so no codes, numbers, URLs or identifiers.
_FARMER_SAFE_REASON = re.compile(r"[A-Za-z][A-Za-z ,.'()-]{0,79}")


def _rejected_message(label: str, reason: Any) -> str:
    """What the farmer is told when the provider definitely did not book."""
    text = " ".join(str(reason or "").split()).rstrip(". ")
    because = f" ({text})" if _FARMER_SAFE_REASON.fullmatch(text) else ""
    return (
        f"{label} booking failed.\n\n"
        f"The booking system did not accept the request{because}, so no visit was booked. "
        "You can try again, or contact your society if it keeps failing."
    )


async def network_create_ai_call_result(
    union_code: str,
    society_code: str,
    farmer_code: str,
    user_id: str,
    species: str,
    *,
    session_id: Optional[str] = None,
    tool_call_id: Optional[str] = None,
) -> NetworkBookingResult:
    """AI-call booking via the network (services:amul-vet-booking) — POSTs a
    Beckn confirm to the booking BPP, which calls PashuGPT CreateAICall.

    Raises on transport/HTTP errors (raise_for_status), exactly as before; the
    caller decides how to surface them.
    """
    return await _network_callback_ai_call_result(
        union_code=union_code,
        society_code=society_code,
        farmer_code=farmer_code,
        species=species,
        session_id=session_id,
        tool_call_id=tool_call_id,
        technician_id=user_id,
    )


async def _network_callback_ai_call_result(
    *,
    union_code: str,
    society_code: str,
    farmer_code: str,
    species: str,
    session_id: Optional[str],
    tool_call_id: Optional[str],
    technician_id: str,
) -> NetworkBookingResult:
    from agents.tools.beckn.operations import OperationState, get_beckn_operation_client

    action_result = await get_beckn_operation_client().confirm_booking(
        union_code=union_code,
        society_code=society_code,
        farmer_code=farmer_code,
        species=species,
        session_id=session_id,
        tool_call_id=tool_call_id,
        technician_id=technician_id,
    )
    operation = action_result.operation
    label = "Artificial insemination call"

    if operation.state is OperationState.NACKED:
        error = (action_result.payload or {}).get("error") or {}
        return NetworkBookingResult(
            ok=False,
            ticket=None,
            message=f"{label} booking failed on the network: {error.get('message', 'request rejected')}",
            authoritative_no_booking=True,
        )
    if operation.state is OperationState.BUSINESS_FAILED:
        error = (action_result.payload or {}).get("error") or {}
        if error.get("code") == BOOKING_REJECTED:
            return NetworkBookingResult(
                ok=False,
                ticket=None,
                message=_rejected_message(label, error.get("message")),
                authoritative_no_booking=True,
            )
        return NetworkBookingResult(
            ok=False,
            ticket=None,
            message=f"{label} booking could not be completed: {error.get('message', 'provider error')}",
            # Conservative: an accepted confirm that later errors is not enough
            # evidence to automatically submit another irreversible booking.
            authoritative_no_booking=False,
        )
    if operation.state is OperationState.TIMED_OUT_PENDING:
        return NetworkBookingResult(
            ok=False,
            ticket=None,
            message=(
                f"{label} booking is still pending confirmation. Please check with your "
                "society before trying again."
            ),
            authoritative_no_booking=False,
        )

    order = ((action_result.payload or {}).get("message") or {}).get("order") or {}
    ticket = order.get("id")
    if operation.state is not OperationState.SUCCEEDED or not ticket:
        return NetworkBookingResult(
            ok=False,
            ticket=None,
            message=f"{label} booking callback did not contain a provider ticket.",
            authoritative_no_booking=False,
        )
    return NetworkBookingResult(
        ok=True,
        ticket=str(ticket),
        message=f"{label} booked successfully via the Beckn network. Ticket: {ticket}",
    )


async def network_create_ai_call(
    union_code: str,
    society_code: str,
    farmer_code: str,
    user_id: str,
    species: str,
) -> str:
    """String-returning wrapper kept for callers that only need the message."""
    result = await network_create_ai_call_result(
        union_code, society_code, farmer_code, user_id, species
    )
    return result.message
