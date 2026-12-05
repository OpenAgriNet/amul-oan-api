"""
Cache layer for farmer data fetched through Beckn (unified chat + voice).

Stale-while-revalidate: reads return cached data immediately and mark it stale;
a background worker refreshes off the request path so slow/unreliable upstream
APIs never block a turn. Freshness is tracked separately from Redis key expiry:
- soft refresh interval: 12h for "found", 2h for "not_found" (env-tunable)
- cache retention (hard delete): 7d (env-tunable)

All three timers are config-driven (app.config.settings). chat (/user) and voice
share the same Redis key per phone, so a farmer cached by one is visible to both.
With the voice route on, the worker's refresh also fetches each animal's record,
which voice answers AI/breeding history questions from.

KNOWN LIMITATION (logged, follow-up): a register-then-immediately-call flow can
keep seeing "not_found" for up to the not_found interval (~2h) — the stale
negative-cache entry is served and isn't re-checked until it crosses its refresh
mark and a read enqueues a background refresh. Lowering
FARMER_NEGATIVE_REFRESH_INTERVAL_SECONDS shrinks the window; the proper fix is
active cache-invalidation on registration (registration flow busts the phone's
cache key), which is cross-service and out of scope for the merge.
"""
import asyncio
import contextvars
import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Optional

from app.core.cache import cache, redis_client, build_cache_key
from app.config import settings
from app.observability import non_turn_root
from app.services.telemetry_stamps import BACKGROUND_JOB, non_turn_v1_metadata
from agents.tools.models.farmer_transport import AnimalRecord, FarmerDataEnvelope, FarmerRecord
from agents.tools.models.union import is_ai_call_banned_union
from agents.tools.beckn.amul import animal_cache_entries, fetch_animal_profile, search_ai_technicians
from agents.tools.response_cache import prefetched
from agents.tools.farmer import normalize_phone_to_mobile
import logging

from app.logging_setup import log_every
from helpers.utils import get_logger

logger = get_logger(__name__)

FARMER_CACHE_TTL = settings.farmer_cache_retention_seconds  # hard retention in Redis (deletion), default 7d
FARMER_REFRESH_INTERVAL = settings.farmer_refresh_interval_seconds  # soft expiry: refresh a "found" record, default 12h
FARMER_NEGATIVE_REFRESH_INTERVAL = settings.farmer_negative_refresh_interval_seconds  # not_found refreshes sooner, default 2h
FARMER_REFRESH_LOCK_TTL = settings.farmer_refresh_lock_ttl_seconds  # dedupe concurrent refreshes
FARMER_COLD_FETCH_TIMEOUT = settings.farmer_cold_fetch_timeout_seconds  # bounded cold/never-cached miss
FARMER_REFRESH_QUEUE_BATCH_SIZE = settings.farmer_refresh_queue_batch_size
FARMER_REFRESH_RETRY_BASE_SECONDS = settings.farmer_refresh_retry_base_seconds
FARMER_REFRESH_RETRY_MAX_SECONDS = settings.farmer_refresh_retry_max_seconds
# Beyond this age a cached record is too stale to serve: the read blocks on a
# bounded API call instead (falls back to the stale record only if that fails).
FARMER_MAX_SERVE_STALE_SECONDS = settings.farmer_max_serve_stale_seconds
FARMER_CACHE_NAMESPACE = "farmer"
FARMER_REFRESH_LOCK_NAMESPACE = "farmer-refresh"
FARMER_REFRESH_QUEUE_NAMESPACE = "farmer-refresh-queue"
FARMER_REFRESH_ATTEMPT_NAMESPACE = "farmer-refresh-attempt"
# Single Redis set holding raw phone numbers awaiting a background refresh.
FARMER_REFRESH_QUEUE_KEY = build_cache_key("pending", namespace=FARMER_REFRESH_QUEUE_NAMESPACE)
# Cap on concurrent per-animal fetches in one refresh, so a large herd (or a
# multi-record phone) can't fan out into hundreds of simultaneous calls.
FARMER_ANIMAL_FETCH_CONCURRENCY = 8
# Each animal a refresh fetches, as it lands, so a tool can say how much of the
# herd is in while the refresh still runs (read_animal_refresh). A Redis hash:
# _PROGRESS_META holds the tag count and start time, every other field a tag.
FARMER_ANIMAL_PROGRESS_NAMESPACE = "farmer-animals-progress"
_PROGRESS_META = "_meta"
_PROGRESS_NO_RECORD = "none"
_PROGRESS_FAILED = "failed"
# A refresh the farmer asked for (an animal's details just changed) skips the
# animal-profile response cache, but not for animals fetched less than this ago.
FARMER_ANIMAL_FORCE_MIN_AGE_SECONDS = 60

# Why a lookup failed, for the voice turn's farmer_context step. Only a lookup
# run through lookup_failure_noted() records it. The fetch tasks the lookup
# starts share the holder, and the first reason stays: a fetch that outlives the
# turn's budget can fail later.
_lookup_failure: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "farmer_lookup_failure", default=None
)


def _note_failure(reason: str) -> None:
    holder = _lookup_failure.get()
    if holder is not None:
        holder.setdefault("reason", reason)


async def lookup_failure_noted(
    lookup: Awaitable[Optional[FarmerDataEnvelope]], holder: dict
) -> Optional[FarmerDataEnvelope]:
    """Await ``lookup``, writing why it failed, if it did, to ``holder["reason"]``."""
    token = _lookup_failure.set(holder)
    try:
        return await lookup
    finally:
        _lookup_failure.reset(token)


def _normalize_cache_phone(phone: str) -> str:
    """Canonical phone for cache keys and queue membership."""
    if not phone:
        return phone
    normalized = normalize_phone_to_mobile(phone)
    return normalized or phone


def _cache_key(phone: str) -> str:
    """Build cache key from phone number hash."""
    return hashlib.sha256(phone.encode()).hexdigest()


def _phone_log_hash(phone: str) -> str:
    return _cache_key(phone)[:8]


def _refresh_lock_key(phone: str) -> str:
    return build_cache_key(_cache_key(phone), namespace=FARMER_REFRESH_LOCK_NAMESPACE)


def _refresh_attempt_key(phone: str) -> str:
    return build_cache_key(_cache_key(phone), namespace=FARMER_REFRESH_ATTEMPT_NAMESPACE)


def _animal_progress_key(phone: str) -> str:
    return build_cache_key(_cache_key(phone), namespace=FARMER_ANIMAL_PROGRESS_NAMESPACE)


def _is_authoritative_envelope(envelope: Optional[FarmerDataEnvelope]) -> bool:
    """Only ``found`` and ``not_found`` may be served to downstream consumers."""
    if envelope is None:
        return False
    return envelope.lookupStatus in {"found", "not_found"}


def technician_lookup_failed(group: dict) -> bool:
    """True when a technician group's lookup failed, as opposed to a society that
    has no technicians. voice-oan-api writes the same keys with ``lookupFailed``."""
    return bool(group.get("techniciansLookupFailed") or group.get("lookupFailed"))


def _record_tags(record: FarmerRecord) -> list[str]:
    raw = record.tagNumbers or record.tagNo or ""
    return [tag.strip() for tag in str(raw).split(",") if tag.strip()]


def _needs_animals(envelope: FarmerDataEnvelope) -> bool:
    """True when voice is on and no refresh has fetched this record's animals yet."""
    if not settings.voice_route_enabled or envelope.animalsFetchedAt:
        return False
    return any(_record_tags(farmer) and not farmer.animals for farmer in envelope.farmers)


def _carry_over_animals(envelope: FarmerDataEnvelope, previous: Optional[FarmerDataEnvelope]) -> list[str]:
    """Keep the cached animals of the tags the farmer still has, and when they were
    fetched. Returns the tags the cached record did not have."""
    if previous is None:
        return []
    known_tags = {tag for farmer in previous.farmers for tag in _record_tags(farmer)}
    cached = {animal.tagNumber: animal for farmer in previous.farmers for animal in farmer.animals}
    new_tags = []
    current_tags = set()
    for farmer in envelope.farmers:
        tags = _record_tags(farmer)
        farmer.animals = [cached[tag] for tag in tags if tag in cached]
        new_tags += [tag for tag in tags if tag not in known_tags]
        current_tags.update(tags)
    envelope.animalsFetchedAt = previous.animalsFetchedAt
    envelope.animalsFailedTags = [tag for tag in previous.animalsFailedTags if tag in current_tags]
    return new_tags


def _seconds_since_iso(value: Optional[str]) -> Optional[float]:
    """Seconds since an ISO timestamp; None when missing or unreadable."""
    if not value:
        return None
    try:
        fetched_at = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (datetime.now(timezone.utc) - fetched_at.astimezone(timezone.utc)).total_seconds()


def animals_age_seconds(envelope: Optional[FarmerDataEnvelope]) -> Optional[float]:
    """Seconds since every animal was last fetched; None when never (or unreadable)."""
    if envelope is None:
        return None
    return _seconds_since_iso(envelope.animalsFetchedAt)


def profile_age_seconds(envelope: Optional[FarmerDataEnvelope]) -> Optional[float]:
    """Seconds since the farmer record was last fetched; None when never (or unreadable).

    The profile form of animals_age_seconds, for tools and context lines that
    say how old the farmer record itself is.
    """
    return _envelope_age_seconds(envelope)


def technicians_age_seconds(envelope: Optional[FarmerDataEnvelope]) -> Optional[float]:
    """Seconds since the AI technician list was last fetched or tried; None when
    never (or unreadable, or cached before the stamp existed)."""
    if envelope is None:
        return None
    return _seconds_since_iso(envelope.aiTechniciansFetchedAt)


def profile_expired(envelope: Optional[FarmerDataEnvelope]) -> bool:
    """True when the farmer record was never fetched, is unreadable, or is past
    its refresh interval: the profile form of animals_expired, on the same
    freshness computation a cache read applies."""
    if envelope is None:
        return True
    return _compute_freshness(envelope)[0]


def _animals_expired(envelope: FarmerDataEnvelope) -> bool:
    """True when the animals were never fetched, or longer ago than a found
    record's refresh interval."""
    age = animals_age_seconds(envelope)
    return age is None or age >= FARMER_REFRESH_INTERVAL


def animals_expired(envelope: FarmerDataEnvelope) -> bool:
    """Public form of the animals' refresh-interval check, for the herd tool."""
    return _animals_expired(envelope)


def _animals_due(envelope: FarmerDataEnvelope) -> bool:
    """True when voice is on, the farmer has tags and their animals are past the
    interval. The record's own clock can be newer (a turn's refresh restarts it
    and keeps the animals), so this is checked on its own."""
    return (
        settings.voice_route_enabled
        and any(_record_tags(farmer) for farmer in envelope.farmers)
        and _animals_expired(envelope)
    )


def _compute_backoff_seconds(attempt_count: int) -> int:
    """Exponential backoff capped at FARMER_REFRESH_RETRY_MAX_SECONDS."""
    if attempt_count <= 0:
        return FARMER_REFRESH_RETRY_BASE_SECONDS
    delay = FARMER_REFRESH_RETRY_BASE_SECONDS * (2 ** (attempt_count - 1))
    return min(delay, FARMER_REFRESH_RETRY_MAX_SECONDS)


async def _get_refresh_attempt_state(phone: str) -> dict[str, Any]:
    try:
        raw = await redis_client.get(_refresh_attempt_key(phone))
        if not raw:
            return {}
        if isinstance(raw, bytes):
            raw = raw.decode()
        if isinstance(raw, str):
            return json.loads(raw)
        if isinstance(raw, dict):
            return raw
    except Exception as e:
        logger.debug("Failed to read farmer refresh attempt state: %s", e)
    return {}


async def _set_refresh_attempt_state(phone: str, state: dict[str, Any]) -> None:
    try:
        ttl = max(FARMER_REFRESH_RETRY_MAX_SECONDS * 2, FARMER_CACHE_TTL)
        await redis_client.set(
            _refresh_attempt_key(phone),
            json.dumps(state),
            ex=ttl,
        )
    except Exception as e:
        logger.warning("Failed to write farmer refresh attempt state: %s", e)


async def _clear_refresh_attempt_state(phone: str) -> None:
    try:
        await redis_client.delete(_refresh_attempt_key(phone))
    except Exception:
        pass


async def farmer_refresh_retry_at(phone: str) -> Optional[str]:
    """When the cache's retry wait for this phone lifts, or None when no wait is
    active. Reads the same attempt state enqueue_farmer_refresh waits on, so a
    tool that wants a refresh now can say when a retry is actually due."""
    phone = _normalize_cache_phone(phone)
    next_retry_at = (await _get_refresh_attempt_state(phone)).get("next_retry_at")
    if not next_retry_at:
        return None
    try:
        retry_after = datetime.fromisoformat(str(next_retry_at).replace("Z", "+00:00"))
    except ValueError:
        return None
    if datetime.now(timezone.utc) < retry_after.astimezone(timezone.utc):
        return str(next_retry_at)
    return None


async def _enqueue_backoff_active(phone: str) -> bool:
    """True when we should skip enqueue because next_retry_at is still in the future."""
    state = await _get_refresh_attempt_state(phone)
    next_retry_at = state.get("next_retry_at")
    if not next_retry_at:
        return False
    try:
        retry_after = datetime.fromisoformat(str(next_retry_at).replace("Z", "+00:00"))
    except ValueError:
        return False
    return datetime.now(timezone.utc) < retry_after.astimezone(timezone.utc)


async def _record_refresh_enqueue_backoff(phone: str) -> None:
    """Schedule the next allowed enqueue after a successful queue insert."""
    state = await _get_refresh_attempt_state(phone)
    attempt_count = int(state.get("attempt_count") or 0)
    delay = _compute_backoff_seconds(max(attempt_count, 1))
    next_retry_at = (datetime.now(timezone.utc) + timedelta(seconds=delay)).isoformat()
    await _set_refresh_attempt_state(
        phone,
        {
            "attempt_count": attempt_count,
            "next_retry_at": next_retry_at,
            "last_outcome": state.get("last_outcome"),
        },
    )


async def _record_refresh_failure(phone: str, *, outcome: str = "error") -> None:
    """Increment attempt count after a failed refresh and extend retry window."""
    state = await _get_refresh_attempt_state(phone)
    attempt_count = int(state.get("attempt_count") or 0) + 1
    delay = _compute_backoff_seconds(attempt_count)
    next_retry_at = (datetime.now(timezone.utc) + timedelta(seconds=delay)).isoformat()
    await _set_refresh_attempt_state(
        phone,
        {
            "attempt_count": attempt_count,
            "next_retry_at": next_retry_at,
            "last_outcome": outcome,
        },
    )


async def _normalize_for_consumer(
    phone: str,
    envelope: Optional[FarmerDataEnvelope],
) -> Optional[FarmerDataEnvelope]:
    """Return only authoritative envelopes; non-authoritative rows become None."""
    if envelope is None:
        return None
    if _is_authoritative_envelope(envelope):
        return envelope
    logger.debug(
            "Farmer cache read: non_authoritative phone_hash=%s lookup_status=%s",
        _phone_log_hash(phone),
        envelope.lookupStatus,
    )
    _note_failure("non_authoritative")
    await enqueue_farmer_refresh(phone)
    return None


def _compute_freshness(envelope: FarmerDataEnvelope) -> tuple[bool, Optional[str], Optional[str]]:
    if not envelope.fetchedAt:
        return True, "missing_fetched_at", None
    try:
        fetched_at = datetime.fromisoformat(envelope.fetchedAt.replace("Z", "+00:00"))
    except ValueError:
        return True, "invalid_fetched_at", None

    interval = (
        FARMER_NEGATIVE_REFRESH_INTERVAL
        if envelope.lookupStatus == "not_found"
        else FARMER_REFRESH_INTERVAL
    )
    if envelope.lookupStatus == "unknown":
        return True, "non_authoritative", None
    refresh_after = fetched_at + timedelta(seconds=interval)
    refresh_after_iso = refresh_after.astimezone(timezone.utc).isoformat()
    is_stale = datetime.now(timezone.utc) >= refresh_after.astimezone(timezone.utc)
    return is_stale, ("expired" if is_stale else None), refresh_after_iso


def _envelope_age_seconds(envelope: Optional[FarmerDataEnvelope]) -> Optional[float]:
    if envelope is None:
        return None
    return _seconds_since_iso(envelope.fetchedAt)


def exceeds_max_serve_stale(envelope: Optional[FarmerDataEnvelope]) -> bool:
    """True when a cached record is too old to serve and the read should block
    on a fresh API call (e.g. background refresh has been failing). Unknown age
    counts as too stale."""
    age = _envelope_age_seconds(envelope)
    if age is None:
        return True
    return age > FARMER_MAX_SERVE_STALE_SECONDS


async def get_cached_farmer_data(phone: str) -> Optional[FarmerDataEnvelope]:
    """Retrieve cached farmer data for a phone number."""
    key = _cache_key(phone)
    try:
        raw = await cache.get(key, namespace=FARMER_CACHE_NAMESPACE)
        if raw and isinstance(raw, dict):
            envelope = FarmerDataEnvelope.model_validate(raw)
            envelope.source = "cache"
            envelope.lookupStatus = envelope.lookupStatus or ("found" if envelope.farmers else "not_found")
            envelope.stale, envelope.staleReason, envelope.refreshAfter = _compute_freshness(envelope)
            if envelope.farmers and "aiTechnicians" not in raw:
                envelope.stale = True
                envelope.staleReason = "missing_ai_technicians"
                envelope.refreshAfter = datetime.now(timezone.utc).isoformat()
            elif any(technician_lookup_failed(group) for group in envelope.aiTechnicians):
                # Retried now, rather than telling callers technicians are
                # unavailable until the record's next scheduled refresh.
                envelope.stale = True
                envelope.staleReason = "ai_technician_lookup_failed"
                envelope.refreshAfter = datetime.now(timezone.utc).isoformat()
            elif _needs_animals(envelope):
                envelope.stale = True
                envelope.staleReason = "missing_animals"
                envelope.refreshAfter = datetime.now(timezone.utc).isoformat()
            elif not envelope.stale and _animals_due(envelope):
                # Re-queued on every read (within the backoff) until a worker
                # refresh fetches them, so one failed refresh is not the last.
                envelope.stale = True
                envelope.staleReason = "animals_expired"
                envelope.refreshAfter = datetime.now(timezone.utc).isoformat()
            return envelope
    except Exception as e:
        logger.warning(f"Failed to read farmer cache for phone hash {key[:8]}...: {e}")
    return None


async def set_cached_farmer_data(phone: str, data: FarmerDataEnvelope) -> None:
    """Store farmer data in cache."""
    key = _cache_key(phone)
    try:
        await cache.set(key, data.model_dump(), ttl=FARMER_CACHE_TTL, namespace=FARMER_CACHE_NAMESPACE)
        logger.debug(f"Cached farmer data for phone hash {key[:8]}... ({len(data.farmers)} records)")
    except Exception as e:
        logger.warning(f"Failed to write farmer cache: {e}")


from agents.tools.farmer import FarmerFetchOutcome, fetch_farmer_info_with_outcome


async def _restamp_kept_record(phone: str, envelope: FarmerDataEnvelope) -> None:
    """When don't-downgrade keeps a 'found' record on an empty upstream, refresh
    its fetchedAt so reads stop block-fetching it every turn — while PRESERVING the
    remaining hard Redis TTL so a genuinely removed farmer still expires on schedule."""
    envelope.fetchedAt = datetime.now(timezone.utc).isoformat()
    key = _cache_key(phone)
    try:
        remaining = await redis_client.ttl(build_cache_key(key, namespace=FARMER_CACHE_NAMESPACE))
        if remaining and remaining > 0:
            await cache.set(key, envelope.model_dump(), ttl=remaining, namespace=FARMER_CACHE_NAMESPACE)
    except Exception as e:
        logger.warning("Failed to restamp kept farmer record (phone hash %s...): %s", key[:8], e)


async def _await_inflight_refresh(
    phone: str, lock_key: str, *, timeout: float, interval: float = 0.1
) -> tuple[Optional[FarmerDataEnvelope], bool]:
    """Poll until the in-flight refresh holding `lock_key` finishes (lock gone),
    bounded by `timeout`. Returns (latest cached value, cleared) — cleared is True
    only if the lock actually released within the window. No cap below `timeout`:
    the request path's outer asyncio.wait_for is the real limiter, and the worker
    passes its own bound — so a slow (~3s) cold-fetch holder is awaited fully
    instead of giving up early and serving stale."""
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    cleared = False
    while loop.time() < deadline:
        await asyncio.sleep(interval)
        try:
            if not await redis_client.exists(lock_key):
                cleared = True
                break
        except Exception:
            break
    return await get_cached_farmer_data(phone), cleared


async def refresh_farmer_data(phone: str, *, background: bool = False) -> Optional[FarmerDataEnvelope]:
    """
    Refresh farmer data from upstream APIs and update Redis.
    Returns the refreshed envelope, or the in-flight refresh's result when the
    lock is busy and clears in time, or None on actual failure / lock-still-busy.

    Every refresh keeps the animals already cached for the tags the farmer still
    has: chat's worker pops from the same queue, and its refresh must not wipe
    what voice fetched. ``background`` is the worker's refresh; with the voice
    route on it fetches new tags' animals, and all of them once the interval has
    passed. A refresh on a turn leaves that to the worker, and queues it when
    the animals are missing or past the interval.
    """
    phone = _normalize_cache_phone(phone)
    lock_key = _refresh_lock_key(phone)
    acquired = False
    enqueue_animals_after_unlock = False
    try:
        acquired = await redis_client.set(lock_key, "1", ex=FARMER_REFRESH_LOCK_TTL, nx=True)
        if not acquired:
            # Another refresh is in-flight. Wait for its result and return that,
            # rather than None — None would make max-serve-stale serve the ancient
            # record and would let the worker drop a queued phone as a no-op.
            logger.debug("Farmer refresh in flight for phone hash %s...; awaiting result", _cache_key(phone)[:8])
            # Noted before the wait: voice's bounded fetch has the same budget as
            # this wait and would note a timeout first. A wait that ends with the
            # record leaves the turn resolved, and the reason is not read.
            _note_failure("refresh_in_flight")
            env, cleared = await _await_inflight_refresh(
                phone, lock_key, timeout=FARMER_COLD_FETCH_TIMEOUT
            )
            if cleared:
                return env
            # Holder outlived our wait — re-queue so the refresh isn't lost
            # (covers the worker path) and signal "not done" to the caller.
            await enqueue_farmer_refresh(phone)
            return None

        records, outcome = await fetch_farmer_info_with_outcome(phone)
        if outcome == FarmerFetchOutcome.FOUND and records:
            envelope = FarmerDataEnvelope.from_records(records, source="api", lookup_status="found")
            envelope.aiTechnicians = await _fetch_ai_technicians(records)
            # Stamped whether the lookup answered or failed: a failed group
            # reads back as "last tried at", not as a list of unknown age.
            envelope.aiTechniciansFetchedAt = datetime.now(timezone.utc).isoformat()
            new_tags = _carry_over_animals(envelope, await get_cached_farmer_data(phone))
            if background and settings.voice_route_enabled:
                if _animals_expired(envelope):
                    await _fetch_animals(envelope, phone=phone)
                elif new_tags:
                    await _fetch_animals(envelope, only=new_tags, phone=phone)
            # Queued once the lock is released (finally): a worker that took the
            # phone while this refresh held the lock would wait for it and keep
            # its envelope, animals still missing. A refresh on a turn also
            # queues animals past the interval: it restarts the record's own
            # clock, so nothing else would fetch them until that runs out.
            enqueue_animals_after_unlock = _needs_animals(envelope) or (
                not background and _animals_due(envelope)
            )
            await set_cached_farmer_data(phone, envelope)
            if any(technician_lookup_failed(group) for group in envelope.aiTechnicians):
                # The backoff stays, so the retry waits for it instead of
                # refreshing on every turn while the lookup keeps failing.
                await _record_refresh_failure(phone, outcome="technician_lookup_failed")
            else:
                await _clear_refresh_attempt_state(phone)
            return envelope

        if outcome == FarmerFetchOutcome.NOT_FOUND:
            existing = await get_cached_farmer_data(phone)
            if existing is not None and existing.lookupStatus == "found":
                logger.info(
                    "Keeping cached farmer data after authoritative empty Beckn response "
                    "(phone hash %s...)",
                    _cache_key(phone)[:8],
                )
                if exceeds_max_serve_stale(existing):
                    await _restamp_kept_record(phone, existing)
                return existing
            envelope = FarmerDataEnvelope.from_records(
                [], source="beckn", lookup_status="not_found"
            )
            await set_cached_farmer_data(phone, envelope)
            await _clear_refresh_attempt_state(phone)
            return envelope

        # Provider/transport error: never replace authoritative cached data.
        _note_failure("provider_error")
        existing = await get_cached_farmer_data(phone)
        if existing is not None and existing.lookupStatus == "found":
            logger.info(
                "Skipping not_found overwrite of good cached farmer data (phone hash %s...)",
                _cache_key(phone)[:8],
            )
            if exceeds_max_serve_stale(existing):
                await _restamp_kept_record(phone, existing)
            await _record_refresh_failure(phone, outcome="error")
            return existing

        await _record_refresh_failure(phone, outcome="error")
        return None
    except Exception as e:
        logger.warning("Farmer refresh failed for phone hash %s...: %s", _cache_key(phone)[:8], e)
        _note_failure("exception")
        await _record_refresh_failure(phone, outcome="exception")
        return None
    finally:
        if acquired:
            await _clear_animal_progress(phone)
            try:
                await redis_client.delete(lock_key)
            except Exception:
                pass
        if enqueue_animals_after_unlock:
            await enqueue_farmer_refresh(phone)


async def enqueue_farmer_refresh(phone: str) -> None:
    """Queue a phone for background refresh (stale-while-revalidate).

    Pushes the raw phone onto a Redis set so a dedicated worker can refresh it
    off the request path. Outcome-based exponential backoff prevents hot phones
    from being re-enqueued every read when upstream keeps failing.
    """
    phone = _normalize_cache_phone(phone)
    if not phone:
        return
    try:
        if await _enqueue_backoff_active(phone):
            logger.debug(
                "Skipping farmer refresh enqueue within backoff window for phone hash %s...",
                _phone_log_hash(phone),
            )
            return
        await redis_client.sadd(FARMER_REFRESH_QUEUE_KEY, phone)
        await _record_refresh_enqueue_backoff(phone)
    except Exception as e:
        logger.warning("Failed to enqueue farmer refresh: %s", e)


async def _revalidate_stale_read(
    phone: str,
    envelope: FarmerDataEnvelope,
    *,
    allow_block_fetch: bool,
) -> FarmerDataEnvelope:
    """SWR read policy for a cached envelope: return immediately; refresh off-path
    when soft-stale. When ``allow_block_fetch`` is True and the record exceeds
    max-serve-stale, block briefly on a bounded upstream fetch before falling
    back to the stale envelope."""
    phone_hash = _phone_log_hash(phone)

    if not envelope.stale:
        logger.debug(
            "Farmer cache read: cache_hit_fresh phone_hash=%s lookup_status=%s",
            phone_hash,
            envelope.lookupStatus,
        )
        return envelope

    if allow_block_fetch and exceeds_max_serve_stale(envelope):
        if await _enqueue_backoff_active(phone):
            logger.debug(
            "Farmer cache read: cold_fetch_deferred phone_hash=%s "
                "lookup_status=%s reason=retry_backoff",
                phone_hash,
                envelope.lookupStatus,
            )
            return envelope

        logger.debug(
            "Farmer cache read: cold_fetch phone_hash=%s lookup_status=%s reason=max_serve_stale",
            phone_hash,
            envelope.lookupStatus,
        )
        refreshed = await refresh_farmer_data_bounded(phone)
        if refreshed is not None:
            logger.debug(
            "Farmer cache read: cold_fetch_success phone_hash=%s lookup_status=%s",
                phone_hash,
                refreshed.lookupStatus,
            )
            return refreshed
        logger.info(
            "Farmer cache read: cold_fetch_fallback_stale phone_hash=%s lookup_status=%s",
            phone_hash,
            envelope.lookupStatus,
        )
        await enqueue_farmer_refresh(phone)
        return envelope

    await enqueue_farmer_refresh(phone)
    logger.debug(
            "Farmer cache read: cache_hit_stale_enqueued phone_hash=%s lookup_status=%s stale_reason=%s",
        phone_hash,
        envelope.lookupStatus,
        envelope.staleReason,
    )
    return envelope


async def get_farmer_data_cached_only(phone: str) -> Optional[FarmerDataEnvelope]:
    """Read farmer context from Redis only; never block on upstream APIs."""
    phone = _normalize_cache_phone(phone)
    cached = await get_cached_farmer_data(phone)
    if cached is None:
        return None
    return await _revalidate_stale_read(phone, cached, allow_block_fetch=False)


def should_refresh_farmer_data(envelope: Optional[FarmerDataEnvelope]) -> bool:
    if envelope is None:
        return True
    return envelope.stale


async def get_or_fetch_farmer_data(phone: str) -> Optional[FarmerDataEnvelope]:
    """Cache-first retrieval for voice turns and the agent's tools.

    Fresh cache hits return immediately. Soft-stale hits are served immediately
    and enqueued for background refresh. Records older than max-serve-stale
    trigger a bounded blocking fetch; cold misses do a full refresh.

    Only authoritative envelopes (``found``, ``not_found``) are returned.
    Legacy/non-authoritative ``unknown`` rows normalize to ``None``.
    """
    phone = _normalize_cache_phone(phone)
    cached = await get_cached_farmer_data(phone)
    if cached:
        result = await _revalidate_stale_read(phone, cached, allow_block_fetch=True)
        return await _normalize_for_consumer(phone, result)

    if await _enqueue_backoff_active(phone):
        logger.debug(
            "Farmer cache read: cold_fetch_deferred phone_hash=%s reason=retry_backoff",
            _phone_log_hash(phone),
        )
        _note_failure("retry_backoff")
        return None

    logger.debug(
            "Farmer cache read: cold_fetch phone_hash=%s reason=cache_miss",
        _phone_log_hash(phone),
    )
    refreshed = await refresh_farmer_data_bounded(phone)
    return await _normalize_for_consumer(phone, refreshed)


# A found record /user/me refreshes, in the background, once it has less than a
# refresh interval left before Redis drops it: 4 days with prod's 3-day interval
# and 7-day retention, 6.5 with the code defaults.
_PROFILE_REFRESH_AFTER = FARMER_CACHE_TTL - FARMER_REFRESH_INTERVAL


async def get_farmer_data_for_profile(phone: str) -> Optional[FarmerDataEnvelope]:
    """The cached record as it is, for the app's profile (/user/me).

    The app shows the farmer's name and profile card from it, never the
    technicians or animal records a refresh also fetches, and it reads far more
    often than farmers talk to the agent: 98% of the farmer reads on 10-11 Nov
    were /user/me (#565). So the read never waits, and a found record is not
    refreshed here until ``_PROFILE_REFRESH_AFTER``, in the background, so that
    Redis never drops the record of a farmer who only opens the app. Voice turns
    and the agent's tools refresh it otherwise, and ``fetchedAt`` tells the app
    when it was last updated.

    A not_found record is still re-checked in the background once its interval
    has passed, so a farmer who registers later shows up. With nothing cached,
    the record is fetched as for every other reader.
    """
    phone = _normalize_cache_phone(phone)
    cached = await get_cached_farmer_data(phone)
    if cached is None:
        return await get_or_fetch_farmer_data(phone)
    if not _is_authoritative_envelope(cached):
        return await _normalize_for_consumer(phone, cached)
    age = _envelope_age_seconds(cached)
    if cached.lookupStatus == "not_found":
        due = cached.stale
    else:
        due = age is None or age >= _PROFILE_REFRESH_AFTER
    if due:
        await enqueue_farmer_refresh(phone)
    logger.info(
        "Farmer cache read: profile_served phone_hash=%s lookup_status=%s age_hours=%s refresh=%s",
        _phone_log_hash(phone),
        cached.lookupStatus,
        None if age is None else round(age / 3600, 1),
        due,
    )
    return cached


# Cold fetches that outlived their turn's budget, held until they finish so the
# event loop does not drop them.
_cold_fetches: set[asyncio.Task] = set()


async def refresh_farmer_data_bounded(
    phone: str, timeout: float = FARMER_COLD_FETCH_TIMEOUT
) -> Optional[FarmerDataEnvelope]:
    """Blocking refresh with a hard timeout, for a cold/never-cached miss.

    On timeout the caller proceeds with no farmer data this turn, but the fetch
    keeps running: it stores what it gets and releases its NX lock in its
    finally, so the next turn reads the farmer from the cache. The phone is
    still queued, and its retry wait keeps the next turn from starting a second
    fetch meanwhile.

    The fetch used to be cancelled here, leaving the farmer to the worker,
    whose refresh fetches every animal before it writes the record (voice,
    2026-10-18..26: p90 8s, p99 37s, max 340s). Beckn operations kept in prod
    Redis on 2026-10-26 show farmer-profile callbacks at p50 1.0s and p99 6.0s,
    so a fetch that ran out usually had its profile a second or two later, with
    the technician search (booking domain, p90 1.3s) still to follow. On voice
    over the same days, 72 of the 140 calls with an unresolved turn recovered
    later in the call, a median 28s (p90 45s) after that turn; until then the
    caller heard "I cannot fetch your details" on each booking request.
    """
    fetch = asyncio.create_task(refresh_farmer_data(phone))
    _cold_fetches.add(fetch)
    fetch.add_done_callback(_cold_fetches.discard)
    try:
        return await asyncio.wait_for(asyncio.shield(fetch), timeout=timeout)
    except asyncio.TimeoutError:
        logger.info(
            "Cold farmer fetch exceeded %.1fs for phone hash %s...; finishing it in the background",
            timeout,
            _cache_key(phone)[:8],
        )
        _note_failure("timeout")
        await enqueue_farmer_refresh(phone)
        return None


async def drain_farmer_refresh_queue_once(batch: int = FARMER_REFRESH_QUEUE_BATCH_SIZE) -> int:
    """Pop up to `batch` queued phones and refresh each. Returns count processed."""
    try:
        members = await redis_client.spop(FARMER_REFRESH_QUEUE_KEY, batch)
    except Exception as e:
        logger.warning("Failed to read farmer refresh queue: %s", e)
        return 0
    if not members:
        return 0
    if isinstance(members, (str, bytes)):
        members = [members]
    processed = 0
    for phone in members:
        try:
            # Its own trace, so the nested API calls have a root. No turn caused it:
            # chat and voice share the queue, so it has no session or pipeline.
            with non_turn_root(
                BACKGROUND_JOB,
                non_turn_v1_metadata(
                    BACKGROUND_JOB,
                    job="farmer_background_refresh",
                    farmer_id=normalize_phone_to_mobile(phone),
                ),
            ):
                await refresh_farmer_data(phone, background=True)
            processed += 1
        except Exception:
            logger.exception("Background farmer refresh failed for a queued phone")
    return processed


# A fetch that failed (as opposed to one that found no record): keeps the cached animal.
_FAILED_FETCH = object()


async def _start_animal_progress(phone: str, total: int) -> None:
    key = _animal_progress_key(phone)
    meta = json.dumps({"total": total, "startedAt": datetime.now(timezone.utc).isoformat()})
    try:
        await redis_client.delete(key)
        await redis_client.hset(key, _PROGRESS_META, meta)
        await redis_client.expire(key, FARMER_REFRESH_LOCK_TTL)
    except Exception as e:
        logger.warning("Failed to start animal refresh progress: %s", e)


async def _record_animal_progress(phone: str, tag: str, value: str) -> None:
    """Publish one animal, and push the lock's and the progress's expiry out: a big
    herd behind a slow upstream can outlast one lock TTL while still landing animals,
    and a lock that lapsed mid-fetch would let a second full refresh start."""
    key = _animal_progress_key(phone)
    try:
        await redis_client.hset(key, tag, value)
        await redis_client.expire(key, FARMER_REFRESH_LOCK_TTL)
        await redis_client.expire(_refresh_lock_key(phone), FARMER_REFRESH_LOCK_TTL)
    except Exception as e:
        logger.debug("Failed to record animal refresh progress: %s", e)


async def _clear_animal_progress(phone: str) -> None:
    try:
        await redis_client.delete(_animal_progress_key(phone))
    except Exception:
        pass


async def _fetch_animals(
    envelope: FarmerDataEnvelope,
    only: Optional[list[str]] = None,
    *,
    phone: Optional[str] = None,
    force_refresh: bool = False,
) -> None:
    """Fetch per-animal records, one Beckn animal-profile call per tag, at most
    FARMER_ANIMAL_FETCH_CONCURRENCY at a time. With ``only``, just those tags,
    added to the ones carried over; otherwise every tag, and the fetch time is
    stamped. Best-effort: a tag that comes back empty is left out, and one whose
    fetch fails keeps what was cached for it and is listed in animalsFailedTags
    (the stamp alone would read as every record current). With ``phone``, each animal is
    published as it lands (read_animal_refresh); ``force_refresh`` skips the
    animal-profile response cache."""
    jobs = [
        (farmer, tag)
        for farmer in envelope.farmers
        for tag in _record_tags(farmer)
        if only is None or tag in only
    ]
    cached = {animal.tagNumber: animal for farmer in envelope.farmers for animal in farmer.animals}
    semaphore = asyncio.Semaphore(FARMER_ANIMAL_FETCH_CONCURRENCY)
    failed: set[str] = set()
    if phone:
        await _start_animal_progress(phone, len(jobs))

    async def _fetch(farmer: FarmerRecord, tag: str) -> Optional[AnimalRecord]:
        record = await _fetch_one(farmer, tag)
        if record is _FAILED_FETCH:
            failed.add(tag)
        if phone:
            if record is _FAILED_FETCH:
                value = _PROGRESS_FAILED
            elif record is None:
                value = _PROGRESS_NO_RECORD
            else:
                value = record.model_dump_json()
            await _record_animal_progress(phone, tag, value)
        return cached.get(tag) if record is _FAILED_FETCH else record

    async def _fetch_one(farmer: FarmerRecord, tag: str):
        async with semaphore:
            try:
                kwargs = {"force_refresh": True} if force_refresh else {}
                animal = await fetch_animal_profile(
                    tag, union_code=farmer.model_dump().get("unionCode"), **kwargs
                )
            except Exception as e:
                logger.warning("Animal profile fetch failed: %s", e)
                return _FAILED_FETCH
        if animal is None:
            return None
        return AnimalRecord(
            tagNumber=tag,
            animalType=animal.animal_type,
            animalName=animal.animal_name,
            breed=animal.breed,
            milkingStage=animal.milking_stage,
            pregnancyStage=animal.pregnancy_stage,
            dateOfBirth=animal.date_of_birth,
            lactationNo=animal.lactation_no,
            lastBreedingActivity=animal.last_breeding_activity,
            lastHealthActivity=animal.last_health_activity,
        )

    # One MGET for the cached profiles instead of a GET per tag (force_refresh skips the read).
    entries = [] if force_refresh else [
        entry
        for farmer, tag in jobs
        for entry in animal_cache_entries(tag, farmer.model_dump().get("unionCode"))
    ]
    async with prefetched(entries):
        animals = await asyncio.gather(*(_fetch(farmer, tag) for farmer, tag in jobs))
    by_farmer: dict[int, list[AnimalRecord]] = {}
    for (farmer, _), animal in zip(jobs, animals):
        if animal is not None:
            by_farmer.setdefault(id(farmer), []).append(animal)
    for farmer in envelope.farmers:
        fetched = by_farmer.get(id(farmer), [])
        farmer.animals = fetched if only is None else farmer.animals + fetched
    if only is None:
        envelope.animalsFetchedAt = datetime.now(timezone.utc).isoformat()
        envelope.animalsFailedTags = sorted(failed)
    else:
        envelope.animalsFailedTags = sorted((set(envelope.animalsFailedTags) - set(only)) | failed)


@dataclass
class AnimalRefresh:
    """A refresh holding this farmer's lock, as the herd tool reads it mid-flight.

    ``total`` is None while the refresh is still on the farmer record and has not
    started on the animals. ``fetched`` maps each tag fetched so far to its record,
    or None when the tag has no record upstream; ``failed`` tags keep what was cached.
    """

    started_at: Optional[str] = None
    total: Optional[int] = None
    fetched: dict[str, Optional[AnimalRecord]] = field(default_factory=dict)
    failed: int = 0


async def read_animal_refresh(phone: str) -> Optional[AnimalRefresh]:
    """The refresh now holding this farmer's lock and what it has fetched so far,
    or None when no refresh holds it (the cached record is then the whole answer)."""
    phone = _normalize_cache_phone(phone)
    try:
        if not await redis_client.exists(_refresh_lock_key(phone)):
            return None
        raw = await redis_client.hgetall(_animal_progress_key(phone)) or {}
    except Exception as e:
        logger.warning("Failed to read animal refresh progress: %s", e)
        return None
    if _PROGRESS_META not in raw:
        return AnimalRefresh()
    try:
        meta = json.loads(raw[_PROGRESS_META])
    except ValueError:
        return AnimalRefresh()
    progress = AnimalRefresh(started_at=meta.get("startedAt"), total=int(meta.get("total") or 0))
    for tag, value in raw.items():
        if tag == _PROGRESS_META:
            continue
        if value == _PROGRESS_FAILED:
            progress.failed += 1
        elif value == _PROGRESS_NO_RECORD:
            progress.fetched[tag] = None
        else:
            try:
                progress.fetched[tag] = AnimalRecord.model_validate_json(value)
            except ValueError:
                progress.failed += 1
    return progress


# Refreshes a tool started, held until they finish so the event loop does not drop them.
_farmer_refreshes: set[asyncio.Task] = set()


async def start_farmer_refresh(phone: str) -> bool:
    """Refresh this farmer's record and technician list now, in this process,
    for a tool that is waiting on them (the profile tool, issue 598): the
    animal form of start_animal_refresh below. refresh_farmer_data takes the
    farmer lock itself, so this only starts the task when no refresh holds
    it; a caller that finds the lock taken joins that refresh by reading
    read_animal_refresh instead.

    Returns False when another refresh holds the lock.
    """
    phone = _normalize_cache_phone(phone)
    try:
        if await redis_client.exists(_refresh_lock_key(phone)):
            return False
    except Exception as e:
        logger.warning("Failed to check the farmer refresh lock for phone hash %s...: %s", _phone_log_hash(phone), e)
        return False
    # Its own trace, as the worker's refresh has: it outlives the tool call and
    # the turn. An empty context, so its root is not opened under the turn's span
    # (asyncio.create_task(context=...) needs Python 3.11), as in
    # start_animal_refresh.
    task = contextvars.Context().run(
        asyncio.get_running_loop().create_task, refresh_farmer_data(phone)
    )
    _farmer_refreshes.add(task)
    task.add_done_callback(_farmer_refreshes.discard)
    return True


# Refreshes a tool started, held until they finish so the event loop does not drop them.
_animal_refreshes: set[asyncio.Task] = set()


async def start_animal_refresh(phone: str, *, force: bool = False) -> bool:
    """Fetch every animal of this farmer now, in this process, for a tool that is
    waiting on them: the worker polls its queue every few seconds and fetches the
    farmer record first. Runs under the farmer's refresh lock and publishes each
    animal as it lands (read_animal_refresh). ``force`` skips the animal-profile
    response cache, for an animal whose details the farmer just changed.

    Returns False when another refresh holds the lock: read its progress instead.
    """
    phone = _normalize_cache_phone(phone)
    lock_key = _refresh_lock_key(phone)
    token = uuid.uuid4().hex
    try:
        acquired = await redis_client.set(lock_key, token, ex=FARMER_REFRESH_LOCK_TTL, nx=True)
    except Exception as e:
        logger.warning("Failed to take the farmer refresh lock for an animal refresh: %s", e)
        return False
    if not acquired:
        return False
    # Its own trace, as the worker's refresh has: it outlives the tool call and the
    # turn. An empty context, so its root is not opened under the turn's span
    # (asyncio.create_task(context=...) needs Python 3.11).
    task = contextvars.Context().run(
        asyncio.get_running_loop().create_task, _refresh_animals_holding_lock(phone, lock_key, token, force)
    )
    _animal_refreshes.add(task)
    task.add_done_callback(_animal_refreshes.discard)
    return True


async def _refresh_animals_holding_lock(phone: str, lock_key: str, token: str, force: bool) -> None:
    try:
        with non_turn_root(
            BACKGROUND_JOB,
            non_turn_v1_metadata(
                BACKGROUND_JOB,
                job="farmer_background_refresh",
                farmer_id=normalize_phone_to_mobile(phone),
            ),
        ):
            key = _cache_key(phone)
            raw = await cache.get(key, namespace=FARMER_CACHE_NAMESPACE)
            if not raw or not isinstance(raw, dict):
                return
            envelope = FarmerDataEnvelope.model_validate(raw)
            if envelope.lookupStatus != "found" or not envelope.farmers:
                return
            await _fetch_animals(envelope, phone=phone, force_refresh=force)
            # The record's own retention runs on: only the animals are new.
            remaining = await redis_client.ttl(build_cache_key(key, namespace=FARMER_CACHE_NAMESPACE))
            if remaining and remaining > 0:
                await cache.set(key, envelope.model_dump(), ttl=remaining, namespace=FARMER_CACHE_NAMESPACE)
    except Exception as e:
        logger.warning("Animal refresh failed for phone hash %s...: %s", _phone_log_hash(phone), e)
    finally:
        # Release only our own lock: if it lapsed and another refresh took it, its
        # lock and progress are not ours to clear.
        try:
            if await redis_client.get(lock_key) == token:
                await _clear_animal_progress(phone)
                await redis_client.delete(lock_key)
        except Exception:
            pass


async def _fetch_ai_technicians(records: list[FarmerRecord]) -> list[dict]:
    if not records:
        return []

    # Keep response shape per farmer while deduping upstream lookups by society:
    # one cache/API lookup per unique (union_code, society_code), then fan out.
    eligible_rows: list[tuple[dict, str, str]] = []
    for record in records:
        data = record.model_dump()
        union_name = data.get("unionName") or data.get("union_name")
        if is_ai_call_banned_union(union_name if isinstance(union_name, str) else None):
            logger.info(
                "Skipping AI technician lookup; union is banned from AI-call booking union=%s",
                union_name,
            )
            continue
        union_code = data.get("unionCode") or data.get("union_code")
        society_code = data.get("societyCode") or data.get("society_code")
        if not union_code or not society_code:
            continue
        eligible_rows.append((data, str(union_code), str(society_code)))

    if not eligible_rows:
        return []

    unique_pairs = sorted({(union_code, society_code) for _, union_code, society_code in eligible_rows})

    async def _lookup_pair(union_code: str, society_code: str) -> tuple[tuple[str, str], Optional[list]]:
        try:
            technicians = await search_ai_technicians(
                union_code=union_code,
                society_code=society_code,
                force_refresh=True,
            )
            return (union_code, society_code), technicians
        except Exception as e:
            # One per farmer request while the provider is down: once per 5 min per worker is enough.
            log_every(
                logger, logging.WARNING, "ai_technician_lookup_failed", 300.0,
                "AI technician lookup failed for union=%s society=%s: %s",
                union_code,
                society_code,
                e,
                extra={"event": "ai_technician_lookup_failed", "step": "farmer_context",
                       "error_type": type(e).__name__},
            )
            return (union_code, society_code), None

    pair_results = await asyncio.gather(
        *(_lookup_pair(union_code, society_code) for union_code, society_code in unique_pairs)
    )
    pair_to_technicians: dict[tuple[str, str], Optional[list]] = dict(pair_results)

    groups: list[dict] = []
    for data, union_code, society_code in eligible_rows:
        technicians = pair_to_technicians.get((union_code, society_code))
        lookup_failed = technicians is None
        groups.append(
            {
                "farmerName": data.get("farmerName"),
                "farmerCode": data.get("farmerCode"),
                "societyName": data.get("societyName"),
                "societyCode": society_code,
                "unionCode": union_code,
                # Preserve fetch failure distinctly from a true empty list.
                "technicians": (
                    None
                    if lookup_failed
                    else [technician.model_dump() for technician in technicians]
                ),
                "techniciansLookupFailed": lookup_failed,
                # voice-oan-api reads this same Redis record and checks only
                # ``lookupFailed``. Without it, a failure written here reads
                # there as a society with no technicians, and is not retried.
                "lookupFailed": lookup_failed,
            }
        )
    return groups
