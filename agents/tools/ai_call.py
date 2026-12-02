"""
Tool for booking an artificial insemination call for a farmer.
"""
import asyncio
import re
import time

import httpx
from pydantic_ai import RunContext
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.tools import ToolDefinition

from agents.deps import FarmerContext
from app.config import settings
from app.core.cache import cache, reserve, ReservationOutcome, release_reservation
from agents.tools.beckn.operations import BecknNotSentError
from agents.tools.models.ai_call import AISpecies, BookingOutcome
from agents.tools.models.union import any_union_banned_from_ai_calls, union_banned_message
from agents.tools.telemetry import reason, report_tool
from app.observability import record_api_result, start_observation
from app.turn.external_writes import acts_externally
from helpers.utils import get_logger

logger = get_logger(__name__)


class InteractiveBooking:
    """One private intent per accepted model attempt; never sends a booking."""

    def __init__(self):
        self.request = None


def _interactive_booking_available(deps) -> bool:
    return (getattr(deps, "_booking_ui", None) is not None and deps.persona == "farmer"
            and _has_farmer_profile(deps) and not any_union_banned_from_ai_calls(deps.farmer_unions))


async def prepare_interactive_booking(ctx: RunContext[FarmerContext], tool_def: ToolDefinition) -> ToolDefinition | None:
    return tool_def if _interactive_booking_available(ctx.deps) else None


async def request_ai_booking(ctx: RunContext[FarmerContext], species: AISpecies | None = None) -> str:
    """Request AI visit pickers and confirmation; this does not book a visit.

    Args:
        ctx: Trusted signed-in farmer and interactive session context.
        species: Cow or buffalo only when clearly specified for this booking; otherwise omit.
    """
    if not _interactive_booking_available(ctx.deps) or not await ctx.deps.ensure_in_scope():
        return "Interactive AI booking is unavailable for this turn."
    selector = getattr(ctx.deps, "_selector_ui", None)
    if selector is not None and selector.request is not None:
        return "A selector workflow is already staged. Request one workflow per turn."
    if ctx.deps._milk_ui is not None and ctx.deps._milk_ui.request is not None:
        return "A milk lookup is already staged. Request one workflow per turn."
    intent = {"species": species.value if species else None}
    ui = ctx.deps._booking_ui
    if ui.request is not None and ui.request != intent:
        return "An AI booking workflow is already staged. Do not replace it in this turn."
    ui.request = intent
    return "AI booking workflow requested. The backend will show technician selection, species if needed, and confirmation. No visit has been booked."


# Redis key namespace for booking reservations. Deliberately NOT config: changing
# it at runtime orphans every in-flight reservation, so a redeploy mid-booking
# would lose the protection it exists to give.
AI_CALL_CACHE_NAMESPACE = "ai_call_booked"

# Shared by both booking routes (direct PashuGPT and Beckn network) so the two
# cannot drift into telling the farmer different things.
ALREADY_BOOKED_MESSAGE = "Artificial insemination call is already booked. Ticket: {ticket}."
# A request for another animal (the other species, or another of the caller's
# farmer records) after the session's booking: nothing new is booked, so it must
# not be told the earlier ticket as if it were its own.
ALREADY_BOOKED_OTHER_ANIMAL_MESSAGE = (
    "No new booking was made: only one artificial insemination booking can be made "
    "per session. This session's booking is for the {booked_species} (ticket {ticket}); "
    "for any other animal, please try again later or contact your society."
)
# A second booking while the session's earlier one is still in flight, or was
# neither confirmed nor refused: that one may have booked the visit.
ALREADY_REQUESTED_MESSAGE = (
    "An artificial insemination call booking was already requested in this session.\n\n"
    "It may have gone through. If it did, you will get an SMS. If no SMS comes, please "
    "check with your society or try again later, so you do not get two visits."
)
# A second booking that waited on the session's earlier one, which then provably
# did not book and released the session.
EARLIER_ATTEMPT_FAILED_MESSAGE = (
    "Artificial insemination call booking failed.\n\n"
    "The booking request made a moment ago in this session did not go through, so no "
    "visit was booked. You can try again."
)
# How long a repeat waits for the ticket of a booking still being made, and how
# often it re-reads the reservation meanwhile. On prod (20 Oct - 6 Nov 2026) a
# booking took 0.33 s at p50 and 1.44 s at p99.
_INFLIGHT_WAIT_SECONDS = 3.0
_INFLIGHT_POLL_SECONDS = 0.15
# Put before the caller's words on the first turn after a booking whose reply
# never reached them.
UNHEARD_BOOKING_NOTE = (
    "**Not yet told to the caller:** an artificial insemination visit was booked earlier "
    "in this call for the {species}, ticket {ticket}. Start your reply by telling them it "
    "is booked and the ticket number, then answer what they said. Do not book it again."
)
OUT_OF_SCOPE_MESSAGE = "This helpline only handles dairy farming and animal husbandry questions."

# With no farmer/technician context the model does not stop — it invents
# identifiers and books anyway. Seen on chat-production in the 30d to
# 2026-09-08: {"union_code":"null",...}, "not_available", and
# U11223/S67890/F12345/T001; all three reached CreateAICall and 500'd.
# Patterns validated on those 30d of chat bookings (n=2,728, 2,423 successful):
# they reject 4 attempts, all of which already failed upstream, and 0 that
# succeeded. Real codes are NOT always numeric (M001, NA4192 book fine), so the
# codes stay loose and the technician id — 24 base64 chars ending "==" on every
# successful booking — is what is checked strictly.
_CODE_PATTERN = re.compile(r"^[A-Za-z0-9/-]{1,12}$")
_TECHNICIAN_ID_PATTERN = re.compile(r"^[A-Za-z0-9+/]{22}==$")
# Farmer-facing line when no farmer record was resolved. Also rendered into the
# system prompt so the agent can say it without first trying the (hidden) tool.
NO_FARMER_PROFILE_MESSAGE = (
    "Artificial insemination (AI) visit booking is not available because we "
    "could not fetch your farmer profile details. You can still ask me general "
    "questions about animal health, breeding, feeding and dairy farming."
)
INVALID_IDENTIFIERS_MESSAGE = (
    "Artificial insemination call booking failed.\n\n"
    "The farmer or technician details are not available."
)


# With two or more technicians the farmer must pick one. Told only the species, the
# model has booked the first technician in the list itself (dev, 5 Nov 2026: "for
# the buffalo" booked Mahesh, whom the farmer never named, and her "send Dinesh"
# then booked a second visit). A pick is the technician's name or mobile number in
# the farmer's own messages, or a position ("the second one", or just "2").
_POSITION_PICK = re.compile(r"\b(first|second|third|fourth|fifth|last|1st|2nd|3rd|4th|5th)\b|^\W*\d\W*$", re.IGNORECASE)
_NAME_SPLIT = re.compile(r"[\s(),.;:/-]+")


def _farmer_texts(messages) -> list[str]:
    """The farmer's own messages in this run: the question and the chat history."""
    return [
        part.content
        for message in messages or []
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


def _farmer_picked(technician, messages) -> bool:
    """True when the farmer's messages name this technician (any part of the name
    of three letters or more, in English or Gujarati, or the start of one, as
    "Dinesh" for DINESHBHAI; or the mobile number) or pick one by position. Without
    the messages there is nothing to check, so it allows."""
    texts = _farmer_texts(messages)
    if not texts:
        return True
    parts = {
        part.casefold()
        for name in (technician.fullName, technician.gujaratiFullName)
        for part in _NAME_SPLIT.split(name or "")
        if len(part) >= 3
    }
    mobile = re.sub(r"\D", "", technician.mobileNumber or "")[-10:]
    for text in texts:
        folded = text.casefold()
        if any(part in folded for part in parts):
            return True
        words = [word for word in _NAME_SPLIT.split(folded) if len(word) >= 4]
        if any(part.startswith(word) for part in parts for word in words):
            return True
        if len(mobile) == 10 and mobile in re.sub(r"\D", "", text):
            return True
        if _POSITION_PICK.search(text):
            return True
    return False


def _choose_technician_message(technicians) -> str:
    choices = "\n".join(
        f"- {t.display_full_name or t.fullName} ({t.mobileNumber})" for t in technicians if t.userId
    )
    return f"No booking was made yet. Please choose the technician you want:\n{choices}"


def _invalid_booking_identifier(
    union_code: str,
    society_code: str,
    farmer_code: str,
    user_id: str,
) -> str | None:
    """Name of the first identifier that cannot be real, else None."""
    for field, value in (
        ("union_code", union_code),
        ("society_code", society_code),
        ("farmer_code", farmer_code),
    ):
        if not _CODE_PATTERN.match((value or "").strip()):
            return field
    if not _TECHNICIAN_ID_PATTERN.match((user_id or "").strip()):
        return "user_id"
    return None

# The network route answered, but neither confirmed nor refused the booking. We
# cannot prove the SMS did not go out, so the reservation is held for the TTL.
UNCONFIRMED_MESSAGE = (
    "The artificial insemination call booking could not be confirmed.\n\n"
    "It may or may not have gone through. If it did, you will get an SMS. If no SMS "
    "comes, please check with your society or try again later, so you do not get two visits."
)
# Said only when the booking provably did not happen.
NOT_SENT_MESSAGE = (
    "Artificial insemination call booking failed.\n\n"
    "Unable to reach the booking network at the moment."
)
REFUSED_MESSAGE = (
    "Artificial insemination call booking failed.\n\n"
    "The booking network did not accept the request."
)


async def _reserve_booking_slot(session_id: str | None, guard: bool | None = None) -> tuple[bool, bool]:
    """Atomic per-session reservation, taken immediately before a write.

    First caller wins; a concurrent submit OR a fallback re-run for the same
    session short-circuits instead of double-booking. Returns
    ``(allowed, owned)``: ``allowed`` False means refuse the booking, ``owned``
    True means we genuinely wrote the reservation key and may release it if the
    booking itself fails.

    ``owned`` is deliberately narrower than ``allowed``. `reserve` fails OPEN:
    if Redis is unavailable it lets the booking through without holding
    anything. Recording that as "reserved" made a later failure delete a key we
    never wrote — quite possibly this session's marker from an EARLIER
    successful booking — voiding the guard for the rest of its TTL. The
    fail-open itself is unchanged (both routes have always proceeded when the
    cache is down); only the bogus release is gone.

    Flag-gated (see the trade-off note in create_ai_call) unless ``guard`` is
    passed. With the guard off, or with no session id, this is a no-op that
    allows the booking.
    """
    if guard is None:
        guard = settings.ai_call_booking_guard_enabled
    if not (guard and session_id):
        return True, False
    outcome = await reserve(session_id, AI_CALL_CACHE_NAMESPACE, settings.ai_call_cooldown_ttl_seconds)
    if outcome is ReservationOutcome.TAKEN:
        logger.info("AI call already booked/in-flight for session %s, skipping", session_id)
        return False, False
    if outcome is ReservationOutcome.UNGUARDED:
        logger.warning(
            "AI call proceeding UNGUARDED for session %s (cache unavailable); "
            "no reservation held, so none will be released",
            session_id,
        )
        return True, False
    return True, True


def _is_provably_pre_send(exc: BaseException) -> bool:
    """True only when the confirm demonstrably never reached the booking BPP.

    DNS failure, connection refused and connect-timeout all fail before a single
    byte of the request is written, as does a confirm that could not be
    configured or recorded (``BecknNotSentError``), so no booking can have been
    made and the reservation is safe to release. Everything else — read/write
    timeout, pool timeout, protocol error, a 5xx, anything unexpected — happened
    at or after the send, and the BPP may already have called PashuGPT and
    texted the farmer. Those are ambiguous by construction and must NOT release.

    Note httpx.ConnectTimeout is checked before the generic timeout types
    precisely because it is the one timeout that is provably pre-send.
    """
    return isinstance(
        exc,
        (
            httpx.ConnectError,       # refused / DNS failure / network unreachable
            httpx.ConnectTimeout,     # never established a connection
            httpx.UnsupportedProtocol,
            httpx.InvalidURL,
            BecknNotSentError,        # not configured, or no operation record
        ),
    )


def _is_refused(exc: BaseException) -> bool:
    """True when the confirm was answered 4xx: refused before the BPP accepted it.

    The transaction bridge answers 401 (bad token) and 404 (unsupported action)
    before it forwards anything, and otherwise relays ONIX's status unchanged.
    The booking BPP never answers 4xx (it refuses with a 200 NACK), so a 4xx
    from ONIX is ONIX refusing the request itself. A 5xx stays ambiguous: the
    bridge's 502 also covers ONIX timing out after it forwarded, and the BPP's
    503 can follow a claim its Redis applied but did not acknowledge, which its
    recovery loop then books.
    """
    return isinstance(exc, httpx.HTTPStatusError) and 400 <= exc.response.status_code < 500


async def _already_booked_message(session_id: str, species_value: str, account: str) -> str:
    """What a second booking in the session is told.

    Only a confirmed booking leaves its ticket on the reservation. A repeat for
    the same farmer record and species gets that booking's ticket back; a
    request for another animal is told nothing new was booked.

    A bare reservation (``True``) means the earlier booking is still being made,
    usually by a request that a newer one has taken over, whose reply will not
    be heard. So the repeat waits for the ticket instead of answering at once
    that the booking may have gone through.
    """
    deadline = time.monotonic() + _INFLIGHT_WAIT_SECONDS
    while True:
        try:
            marker = await cache.get(session_id, namespace=AI_CALL_CACHE_NAMESPACE)
        except Exception as e:
            logger.warning("Failed to read AI call reservation: %s", e)
            return ALREADY_REQUESTED_MESSAGE
        if marker is not True or time.monotonic() >= deadline:
            break
        await asyncio.sleep(_INFLIGHT_POLL_SECONDS)

    if marker is None:
        # The reservation existed when this repeat was turned away, so the
        # earlier booking released it: that one provably did not book.
        return EARLIER_ATTEMPT_FAILED_MESSAGE
    if isinstance(marker, dict) and marker.get("ticket"):
        booked_species = marker.get("species")
        booked_account = marker.get("account")
        if (booked_species and booked_species != species_value) or (
            booked_account and booked_account != account
        ):
            return ALREADY_BOOKED_OTHER_ANIMAL_MESSAGE.format(
                booked_species=booked_species, ticket=marker["ticket"]
            )
        return ALREADY_BOOKED_MESSAGE.format(ticket=marker["ticket"])
    # Still in flight after the wait, or settled without a ticket.
    return ALREADY_REQUESTED_MESSAGE


async def unheard_booking_note(session_id: str | None, history) -> str | None:
    """The call's booking, when no reply that reached the caller has told it.

    A request that a newer one takes over is neither heard nor saved to the
    call's history, but a booking it made stands. Its ticket is on the
    reservation; a turn that was heard and told it, through the booking tool or
    this note, has the ticket in the history.
    """
    if not session_id:
        return None
    try:
        marker = await cache.get(session_id, namespace=AI_CALL_CACHE_NAMESPACE)
    except Exception as e:
        logger.warning("Failed to read AI call reservation: %s", e)
        return None
    ticket = marker.get("ticket") if isinstance(marker, dict) else None
    if not ticket:
        return None
    # The ticket on its own: a short one inside a farmer code or a phone number
    # was not told.
    told = re.compile(rf"(?<![0-9A-Za-z]){re.escape(str(ticket))}(?![0-9A-Za-z])")
    if any(told.search(str(message)) for message in history):
        return None
    return UNHEARD_BOOKING_NOTE.format(species=marker.get("species"), ticket=ticket)


async def session_booking_confirmed(session_id: str) -> bool:
    """A confirmed ticket sits on this session's reservation (see above)."""
    try:
        marker = await cache.get(session_id, namespace=AI_CALL_CACHE_NAMESPACE)
    except Exception as e:
        logger.warning("Failed to read AI call reservation: %s", e)
        return False
    return isinstance(marker, dict) and bool(marker.get("ticket"))


async def _mark_session_booked(
    session_id: str | None,
    ticket: str | None,
    species_value: str,
    account: str,
    guard: bool | None = None,
) -> None:
    """Mark this session as booked so a re-run (or retry) does not double-book.

    With no ticket when the booking may have gone through but was not
    confirmed: the session stays held, and a repeat stops waiting for a ticket.
    """
    if guard is None:
        guard = settings.ai_call_booking_guard_enabled
    if guard and session_id:
        try:
            await cache.set(
                session_id,
                {"ticket": ticket, "species": species_value, "account": account},
                ttl=settings.ai_call_cooldown_ttl_seconds,
                namespace=AI_CALL_CACHE_NAMESPACE,
            )
        except Exception as e:
            logger.warning("Failed to set AI call cooldown: %s", e)


def _has_farmer_profile(deps) -> bool:
    return (
        getattr(deps, "farmer_profile_status", None) == "found"
        and bool((getattr(deps, "mobile", None) or "").strip())
    )


async def prepare_create_ai_call(
    ctx: RunContext[FarmerContext], tool_def: ToolDefinition
) -> ToolDefinition | None:
    """Hide create_ai_call unless a farmer record was resolved this turn.

    Every booking identifier and technician option comes from the resolved
    farmer context. Without it the model invents codes (see the note on
    _CODE_PATTERN), so the tool is withheld from the schema instead and the
    prompt tells the agent booking is unavailable.
    """
    if getattr(ctx.deps, "_booking_ui", None) is not None:
        return None
    if _has_farmer_profile(ctx.deps):
        return tool_def
    logger.info(
        "Hiding create_ai_call tool because farmer_profile_status=%s",
        ctx.deps.farmer_profile_status,
    )
    return None


@acts_externally  # books an AI technician visit
async def create_ai_call(
    ctx: RunContext[FarmerContext],
    union_code: str,
    society_code: str,
    farmer_code: str,
    user_id: str,
    species: AISpecies,
) -> str:
    """
    Book an artificial insemination (beech daan / બીજ દાન) call for a farmer.
    Extract union_code, society_code, farmer_code, and the selected AI technician user_id
    from the farmer context in the system prompt.
    If these details are not available, tell the farmer their details are not available right now.
    Ask the farmer whether the booking is for a cow (ગાય) or buffalo (ભેંસ) before calling this tool.
    Never ask the farmer to speak an internal technician ID. Use the selected technician option
    already present in farmer context.
    If Farmer Profile says AI call booking is not allowed for this union, tell the farmer
    Kindly contact your Milk Society to book the service. Do not ask which technician and do not book.

    Args:
        ctx: The run context (automatically provided).
        union_code: Union code for the farmer from farmer context.
        society_code: Society code for the farmer from farmer context.
        farmer_code: Farmer code for the farmer from farmer context.
        user_id: Selected AI technician user ID mapped from farmer context.
        species: Species to book the AI call for. Use `cow` or `buffalo`.

    Returns:
        str: Formatted result with assigned AIT details and ticket number,
             or a message if booking fails.
    """
    if getattr(ctx.deps, "_booking_ui", None) is not None:
        return "Use request_ai_booking. Interactive bookings require picker selection and confirmation."
    session_id = ctx.deps.session_id if ctx and ctx.deps else None
    tool_call_id = getattr(ctx, "tool_call_id", None)
    logger.info(
        "Create AI call tool invoked session=%s species=%s",
        session_id,
        species.value,
    )

    # Booking idempotency is a PRODUCT TRADE-OFF, so it is a config flag rather
    # than a code decision — the two branches disagreed about it and kept
    # conflicting on every promote.
    #
    # OFF (default): a farmer can book multiple AI visits in one session, including
    # the same species with the same technician (two cows in heat is a real case).
    # Cost: an OSS->managed fallback re-run can re-fire this tool and duplicate the
    # booking — accepted, with the upstream CreateAICall API as the backstop.
    #
    # ON: first caller wins per session (Redis SET NX, shared across containers),
    # so no duplicate booking and no duplicate SMS. Cost: a legitimate second
    # booking inside the TTL is refused. amul-prod has historically run this way.
    #
    #
    # Both protections below run before the Beckn booking operation.

    # On the voice path moderation runs concurrently with the agent, so wait for its
    # verdict before writing: a query it rejected never books. A turn it could not
    # check (failed open) still books, logged by ensure_in_scope. On chat a rejected
    # query never reaches the agent, so this passes there.
    if not await ctx.deps.ensure_in_scope():
        logger.info("AI call blocked: query failed moderation; session=%s", session_id)
        return OUT_OF_SCOPE_MESSAGE

    # Union ban is a policy gate, not a booking write: refuse before Redis
    # reservation and before either PashuGPT or Beckn. farmer_unions may be
    # missing on test stubs and on unsigned-in turns — those are not banned.
    farmer_unions = getattr(ctx.deps, "farmer_unions", []) if ctx and ctx.deps else []
    if any_union_banned_from_ai_calls(farmer_unions):
        logger.info(
            "AI call blocked: union banned from AI-call booking unions=%s session=%s",
            farmer_unions,
            session_id,
        )
        lang_code = getattr(ctx.deps, "lang_code", None) if ctx and ctx.deps else None
        return union_banned_message(lang_code)

    # Defense in depth for the prepare gate: no resolved farmer means no
    # account or technician lookup against the upstream APIs.
    if not _has_farmer_profile(ctx.deps if ctx else None):
        logger.info(
            "AI call blocked: no farmer profile status=%s session=%s",
            getattr(ctx.deps, "farmer_profile_status", None) if ctx else None,
            session_id,
        )
        report_tool("error", "no farmer profile")
        return NO_FARMER_PROFILE_MESSAGE

    # An invented identifier cannot be resolved or booked.
    invalid_field = _invalid_booking_identifier(union_code, society_code, farmer_code, user_id)
    if invalid_field is not None:
        logger.warning(
            "AI call blocked: invalid %s; union=%s society=%s",
            invalid_field, union_code, society_code,
        )
        report_tool("error", f"invalid {invalid_field}")
        return INVALID_IDENTIFIERS_MESSAGE

    from agents.tools.beckn.amul import resolve_authenticated_account, search_ai_technicians

    mobile = (getattr(ctx.deps, "mobile", None) or "").strip()
    if not mobile:
        report_tool("error", "no signed-in mobile")
        return (
            "Artificial insemination call booking failed.\n\n"
            "Your signed-in farmer profile is not available."
        )
    try:
        account = await resolve_authenticated_account(
            mobile,
            union_code=union_code,
            society_code=society_code,
            farmer_code=farmer_code,
            session_id=session_id,
            tool_call_id=tool_call_id,
        )
        if account is None:
            report_tool("error", "the account is not on the signed-in profile")
            return (
                "Artificial insemination call booking failed.\n\n"
                "The selected farmer account does not belong to your signed-in profile."
            )
        technicians = await search_ai_technicians(
            union_code=account.union_code,
            society_code=account.society_code,
            session_id=session_id,
            tool_call_id=tool_call_id,
            force_refresh=True,
        )
        technician = next((candidate for candidate in technicians if candidate.userId == user_id), None)
        if technician is None or not technician.userId:
            report_tool("error", "the technician is not available for the society")
            return (
                "Artificial insemination call booking failed.\n\n"
                "The selected technician is not available for your society."
            )
    except Exception as exc:
        logger.warning("AI booking identity verification failed: %s", exc)
        report_tool("unavailable", f"identity verification: {reason(exc)}")
        return (
            "Artificial insemination call booking failed.\n\n"
            "Unable to verify your farmer and technician details at the moment."
        )
    if len(technicians) > 1 and not _farmer_picked(technician, getattr(ctx, "messages", None)):
        logger.info("AI call held: the farmer has not picked a technician; session=%s", session_id)
        report_tool("error", "the farmer has not picked a technician")
        return _choose_technician_message(technicians)
    union_code = account.union_code
    society_code = account.society_code
    farmer_code = account.farmer_code
    user_id = technician.userId

    _ai_tool_input = {
        "union_code": union_code,
        "society_code": society_code,
        "farmer_code": farmer_code,
        "user_id": user_id,
        "species": species.value,
    }

    return await _book_via_network(
        union_code,
        society_code,
        farmer_code,
        user_id,
        species,
        session_id,
        _ai_tool_input,
        tool_call_id=tool_call_id,
    )


async def _book_via_network(
    union_code: str,
    society_code: str,
    farmer_code: str,
    user_id: str,
    species: AISpecies,
    session_id: str | None,
    _ai_tool_input: dict,
    tool_call_id: str | None = None,
    guard: bool | None = None,
    heat_alert_event_id: str | None = None,
) -> str:
    result = await book_ai_call_result(
        union_code, society_code, farmer_code, user_id, species, session_id,
        _ai_tool_input, tool_call_id, guard, heat_alert_event_id,
    )
    return result.message


async def book_ai_call_result(
    union_code: str,
    society_code: str,
    farmer_code: str,
    user_id: str,
    species: AISpecies,
    session_id: str | None,
    _ai_tool_input: dict,
    tool_call_id: str | None = None,
    guard: bool | None = None,
    heat_alert_event_id: str | None = None,
) -> BookingOutcome:
    """Book via the Amul Beckn network with moderation and idempotency guards.

    ``guard`` overrides AI_CALL_BOOKING_GUARD_ENABLED. Voice passes True: it
    allows one booking per call.
    """
    from agents.tools.beckn.network import network_create_ai_call_result

    logger.info(
        "AI call booking via Beckn network union=%s society=%s",
        union_code,
        society_code,
    )

    # What a repeat in this session is matched against.
    account = f"{union_code}/{society_code}/{farmer_code}"

    # Atomic reservation immediately before the irreversible write.
    _allowed, _owned = await _reserve_booking_slot(session_id, guard)
    if not _allowed:
        return BookingOutcome(status="already_requested", message=await _already_booked_message(session_id, species.value, account))

    # The booking as an API step (turn.v1's "<api name>" SPAN): ok out, level ERROR
    # with the reason when the visit was not booked.
    with start_observation("ai_call_booking", input=_ai_tool_input) as ai_tool_obs:
        try:
            result = await network_create_ai_call_result(
                union_code,
                society_code,
                farmer_code,
                user_id,
                species.value,
                session_id=session_id,
                tool_call_id=tool_call_id,
            )
        except Exception as e:
            # An earlier version of this comment claimed "a transport failure
            # means no booking happened". That overclaims. The confirm travels
            # BAP -> booking BPP -> PashuGPT -> SMS to a real farmer; a read
            # timeout or a mid-chain 502/504 can land AFTER PashuGPT was called
            # and the SMS sent. Only a failure that provably never left us is
            # safe to release on, and so is an explicit refusal.
            pre_send = _is_provably_pre_send(e)
            refused = _is_refused(e)
            if _owned and (pre_send or refused):
                await release_reservation(session_id, AI_CALL_CACHE_NAMESPACE)
            logger.warning(
                "Network AI call errored for union=%s society=%s species=%s "
                "pre_send=%s refused=%s reservation=%s: %r",
                union_code,
                society_code,
                species.value,
                pre_send,
                refused,
                "released" if (_owned and (pre_send or refused)) else "held",
                e,
            )
            if pre_send:
                failure_message = NOT_SENT_MESSAGE
            elif refused:
                failure_message = REFUSED_MESSAGE
            else:
                # Ambiguous: hold the reservation for the TTL. The trade-off is
                # deliberate — a possible ~30-minute lockout is preferable to a
                # possible duplicate visit and duplicate SMS.
                failure_message = UNCONFIRMED_MESSAGE
                if _owned:
                    await _mark_session_booked(session_id, None, species.value, account, guard)
            record_api_result(
                ai_tool_obs,
                ok=False,
                reason=f"booking request: {reason(e)}",
                pre_send_failure=pre_send,
                refused=refused,
                message=failure_message,
            )
            report_tool("error" if refused else "unavailable", f"booking request: {reason(e)}")
            return BookingOutcome(status="not_sent" if pre_send else "rejected" if refused else "unconfirmed", message=failure_message)

        if not result.ok:
            # Release only on an authoritative "I did not book": a NACK, or the
            # BPP's BOOKING_REJECTED (PashuGPT answered and refused). A failure
            # the BPP did not vouch for — e.g. a 200 with no order id — keeps
            # the reservation, same rule as the ambiguous exceptions above.
            if _owned and result.authoritative_no_booking:
                await release_reservation(session_id, AI_CALL_CACHE_NAMESPACE)
            elif _owned:
                await _mark_session_booked(session_id, None, species.value, account, guard)
            logger.info(
                "Network AI call failed for union=%s society=%s species=%s "
                "authoritative=%s reservation=%s",
                union_code,
                society_code,
                species.value,
                result.authoritative_no_booking,
                "released" if (_owned and result.authoritative_no_booking) else "held",
            )
            # Only a refusal is told as a failure. A pending confirm, any other
            # provider error after the BPP accepted it, or a callback with no
            # ticket may all have booked the visit, and the farmer is told so.
            told = result.message if result.authoritative_no_booking else UNCONFIRMED_MESSAGE
            record_api_result(
                ai_tool_obs,
                ok=False,
                reason=result.message,
                authoritative_no_booking=result.authoritative_no_booking,
                message=result.message,
            )
            report_tool("error" if result.authoritative_no_booking else "unavailable", result.message)
            return BookingOutcome(status="rejected" if result.authoritative_no_booking else "unconfirmed", message=told)

        # Mark this session as booked so a re-run (or retry) does not double-book.
        await _mark_session_booked(session_id, result.ticket, species.value, account, guard)
        if heat_alert_event_id:
            from app.services.heat_alert_call import mark_booked

            await mark_booked(heat_alert_event_id)

        logger.info(
            "Network AI call succeeded for union=%s society=%s species=%s ticket=%s",
            union_code,
            society_code,
            species.value,
            result.ticket,
        )
        record_api_result(ai_tool_obs, ok=True, ticket_number=result.ticket, message=result.message)
        return BookingOutcome(status="confirmed", message=result.message, ticket=result.ticket)
