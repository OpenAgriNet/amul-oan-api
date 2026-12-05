"""refresh_farmer_profile: the signed-in farmer's profile and AI technicians,
for chat and voice (issue 598).

The context both surfaces build says the farmer cache is fresh or stale and
when it refreshes, but not when the record was fetched, and a failed
technician lookup reads only as "temporarily unavailable". So the agent
cannot tell a two-hour-old record from a four-day-old one, nor say when a
failed technician lookup last ran. find_animals already solved this for the
animal records on the same cache envelope; this tool is the same pattern for
the record and the technician list that refresh writes with it: how old each
is, whether a refresh is running and how far it has got, and a refresh that
fetches them again now, bounded by the wait below and by the lock and retry
wait the cache already uses.
"""
import asyncio
import json
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic_ai import RunContext
from pydantic_ai.tools import ToolDefinition

from agents.deps import FarmerContext
from agents.tools.farmer_cache import (
    FARMER_ANIMAL_FORCE_MIN_AGE_SECONDS,
    farmer_refresh_retry_at,
    get_farmer_data_cached_only,
    get_or_fetch_farmer_data,
    profile_age_seconds,
    profile_expired,
    read_animal_refresh,
    start_farmer_refresh,
    technician_lookup_failed,
    technicians_age_seconds,
)
from agents.tools.herd import POLL_SECONDS, WAIT_SECONDS
from agents.tools.models.farmer_transport import FarmerDataEnvelope
from agents.tools.telemetry import report_tool
from helpers.utils import get_logger

logger = get_logger(__name__)


def _seconds_since(iso: Optional[str]) -> Optional[float]:
    if not iso:
        return None
    try:
        then = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (datetime.now(timezone.utc) - then.astimezone(timezone.utc)).total_seconds()


def _refresh_line(progress, refreshed: bool, expired: bool) -> str:
    """The profile form of the herd tool's refresh line: what state the farmer
    record refresh is in, in the same words."""
    if progress is None:
        if not refreshed:
            return "none running"
        return "finished, but the farmer record was not updated" if expired else "finished just now"
    if progress.total is None:
        return "running: updating the farmer record, technicians not fetched yet"
    started = _seconds_since(progress.started_at)
    ago = f", started {int(started)} s ago" if started is not None else ""
    return f"running: {len(progress.fetched)} of {progress.total} animal records fetched{ago}"


def _technician_groups(envelope: FarmerDataEnvelope) -> list[dict]:
    groups = []
    for group in envelope.aiTechnicians or []:
        technicians = []
        for technician in group.get("technicians") or []:
            row = {}
            if technician.get("userId"):
                row["id"] = technician["userId"]
            if technician.get("fullName"):
                row["name"] = technician["fullName"]
            if technician.get("mobileNumber"):
                row["mobile_number"] = technician["mobileNumber"]
            technicians.append(row)
        groups.append({
            "farmer_name": group.get("farmerName"),
            "society_name": group.get("societyName"),
            "society_code": group.get("societyCode"),
            "union_code": group.get("unionCode"),
            "lookup_failed": technician_lookup_failed(group),
            "technicians": technicians,
        })
    return groups


def _note(*, groups: list[dict], tech_fetched_at: Optional[str], retry_running: bool,
          retry_at: Optional[str], expired: bool, progress, blocked_by_retry: bool) -> str:
    """What the agent may conclude, said plainly, so a failed lookup never
    reads as "this society has no technicians"."""
    failed = [group for group in groups if group["lookup_failed"]]
    if failed:
        when = f"last tried at {tech_fetched_at}" if tech_fetched_at else "last tried at an unknown time"
        if retry_running:
            retry = "A refresh is running now; a later call will see its result."
        elif retry_at:
            retry = f"The next retry is due after {retry_at}."
        else:
            retry = "Call again with refresh=True to try the lookup again."
        return (
            f"The technician lookup failed for {len(failed)} group(s), {when}. "
            f"Do not say the society has no technicians. {retry}"
        )
    if progress is not None:
        return (
            "A refresh is still running. Answer from the records below and say they "
            "may change when it lands; do not call again in this reply to chase it."
        )
    if blocked_by_retry:
        return (
            f"The farmer record is older than its refresh interval, but the cache "
            f"retry wait runs until {retry_at}, so no refresh was started. Say the "
            "record may be out of date."
        )
    if expired:
        return (
            "The farmer record is older than its refresh interval and could not be "
            "refreshed now. Say the record may be out of date, not that nothing has changed."
        )
    return "Farmer and technician records below."


async def _profile(
    ctx: RunContext[FarmerContext],
    *,
    spoken: bool,
    refresh: bool,
) -> str:
    mobile = (getattr(ctx.deps, "mobile", None) or "").strip()
    if not mobile:
        report_tool("error", "no registered phone on the session")
        return "The farmer profile is not available in this session."
    # The retry wait is read before the record: a stale read enqueues a
    # background refresh and stamps its own cooldown, and that must not block
    # this tool's refresh. Only a wait already running, from failed attempts,
    # blocks a start below.
    retry_at = await farmer_refresh_retry_at(mobile)
    # Voice is on a live call and its turn already loaded the record: never block
    # on upstream for it, as find_animals_spoken does not. Chat builds its
    # context elsewhere and may need the fetch.
    envelope = await (get_farmer_data_cached_only if spoken else get_or_fetch_farmer_data)(mobile)
    if envelope is None or envelope.lookupStatus != "found" or not envelope.farmers:
        report_tool("unavailable", "no cached farmer record")
        return "The farmer profile is not available right now."

    age = profile_age_seconds(envelope)
    force = refresh and (age is None or age >= FARMER_ANIMAL_FORCE_MIN_AGE_SECONDS)
    blocked_by_retry = retry_at is not None and (force or profile_expired(envelope))
    before_fetched_at = envelope.fetchedAt

    # Join a refresh that is running, or start one when the record is past its
    # interval or the farmer says something changed, respecting the cache's
    # retry wait; then wait a little for it, as find_animals does.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + WAIT_SECONDS
    tried_start, refreshed, started_now = False, False, False
    progress = None
    while True:
        progress = await read_animal_refresh(mobile)
        if progress is None:
            if refreshed:
                envelope = await get_farmer_data_cached_only(mobile) or envelope
                if envelope.fetchedAt != before_fetched_at:
                    break
            if (
                retry_at is None
                and not tried_start
                and (force or profile_expired(envelope))
                and loop.time() < deadline
            ):
                tried_start = True
                # False when another refresh took the lock first: the next read joins it.
                started_now = await start_farmer_refresh(mobile)
                refreshed = refreshed or started_now
                continue
            if started_now and loop.time() < deadline:
                # The refresh this call started has not taken the lock yet (its
                # task has not run): poll until it does, or the wait ends.
                await asyncio.sleep(POLL_SECONDS)
                continue
            break
        refreshed = True
        if loop.time() >= deadline:
            break
        await asyncio.sleep(POLL_SECONDS)

    if refreshed:
        # One last read, so the answer and the refresh line describe the same
        # record when the refresh lands between the last poll and here.
        envelope = await get_farmer_data_cached_only(mobile) or envelope
        progress = await read_animal_refresh(mobile)

    groups = _technician_groups(envelope)
    tech_failed = any(group["lookup_failed"] for group in groups)
    # A refresh that ran but left fetchedAt unchanged did not update the
    # record: on a provider error the cache keeps the old envelope and stamps
    # the failure only in its attempt state, so expiry alone would call that
    # "finished just now" on a young record.
    not_updated = refreshed and progress is None and envelope.fetchedAt == before_fetched_at
    expired = progress is None and (profile_expired(envelope) or not_updated)
    if (tech_failed or expired) and progress is None:
        retry_at = await farmer_refresh_retry_at(mobile) or retry_at
    # Records cached before the stamp existed were stamped at fetchedAt just
    # before the technician fetch in the same refresh, so it stands in.
    tech_fetched_at = envelope.aiTechniciansFetchedAt or envelope.fetchedAt
    tech_age_seconds = technicians_age_seconds(envelope)
    if tech_age_seconds is None and envelope.aiTechniciansFetchedAt is None:
        tech_age_seconds = profile_age_seconds(envelope)
    age = profile_age_seconds(envelope)
    retry_running = progress is not None
    refresh_line = _refresh_line(progress, refreshed, expired)

    first = envelope.farmers[0].model_dump()
    farmer = {
        "records": len(envelope.farmers),
        "farmer_name": first.get("farmerName"),
        "farmer_code": first.get("farmerCode"),
        "society_name": first.get("societyName"),
        "society_code": first.get("societyCode") or first.get("society_code"),
        "union_name": first.get("unionName") or first.get("union_name"),
        "union_code": first.get("unionCode") or first.get("union_code"),
        "fetched_at": envelope.fetchedAt,
        "age_hours": round(age / 3600, 1) if age is not None else None,
        "current": bool(envelope.farmers) and progress is None and not expired and not tech_failed,
        "refresh": refresh_line,
    }
    technicians: dict[str, Any] = {
        "fetched_at": tech_fetched_at,
        "age_hours": round(tech_age_seconds / 3600, 1) if tech_age_seconds is not None else None,
        "last_tried_at": tech_fetched_at,
        "retry_running": retry_running,
        "next_retry_at": retry_at,
        "refresh": refresh_line,
        "groups": groups,
    }
    result = {
        "farmer": farmer,
        "technicians": technicians,
        "note": _note(
            groups=groups,
            tech_fetched_at=tech_fetched_at,
            retry_running=retry_running,
            retry_at=retry_at,
            expired=expired,
            progress=progress,
            blocked_by_retry=blocked_by_retry and progress is None and not refreshed,
        ),
    }
    logger.info(
        "refresh_farmer_profile records=%s technician_groups=%s failed=%s refresh=%s started=%s",
        len(envelope.farmers), len(groups), tech_failed, retry_running, started_now,
    )
    return json.dumps(result, ensure_ascii=False, default=str)


async def refresh_farmer_profile(
    ctx: RunContext[FarmerContext],
    refresh: bool = False,
) -> str:
    """Look up the signed-in farmer's profile and AI technicians, and say how old they are.

    Returns the farmer's name, codes and society, when the record was last
    fetched and how many hours ago, whether a refresh is running and how far
    it has got, and the AI technician groups for booking, each with when the
    technician list was last fetched or tried. A group whose lookup failed
    says so and when it last ran: never tell the farmer a society has no
    technicians from a failed group. Read its note before answering.

    It refreshes the record and technician list itself when they are past
    their refresh interval, unless the cache's retry wait is still running.

    Args:
        refresh: True when the farmer says their details changed recently (a new society, a recorded society is wrong) or a technician who was listed has left: fetches the farmer record and technician list again now. The result is used in this reply when it arrives in time. A refresh that ran in the last minute is not repeated.
    """
    return await _profile(ctx, spoken=False, refresh=refresh)


async def refresh_farmer_profile_spoken(
    ctx: RunContext[FarmerContext],
    refresh: bool = False,
) -> str:
    """Voice's refresh_farmer_profile: reads the cached record only, so a live
    call never waits on a cold upstream fetch."""
    return await _profile(ctx, spoken=True, refresh=refresh)


# The model sees one tool on both surfaces: the chat docstring, and its name.
refresh_farmer_profile_spoken.__doc__ = refresh_farmer_profile.__doc__
refresh_farmer_profile_spoken.__name__ = refresh_farmer_profile_spoken.__qualname__ = "refresh_farmer_profile"


async def prepare_refresh_farmer_profile(
    ctx: RunContext[FarmerContext], tool_def: ToolDefinition
) -> Optional[ToolDefinition]:
    """Only for a turn whose farmer record was resolved for the signed-in mobile:
    the lookup is keyed by that mobile alone (find_animals' gate)."""
    if ctx.deps is not None and ctx.deps.has_farmer_profile():
        return tool_def
    return None
