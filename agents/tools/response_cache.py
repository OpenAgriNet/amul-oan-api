"""Shared cache-aside policy for agent-facing read tools.

The Beckn adapters remain the public interface.  This module only handles
successful response reuse and deliberately fails open when Redis is unavailable
or a cached value can no longer be decoded.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypeVar

from app.config import settings
from app.core.cache import cache
from helpers.utils import get_logger

logger = get_logger(__name__)

_CACHE_NAMESPACE = "agent-tool-response-v1"
_CACHE_VERSION = 1
T = TypeVar("T")
# Entries read ahead by prefetched(): cache key -> raw cached value (None = miss).
_prefetched: ContextVar[dict[str, Any] | None] = ContextVar("agent_response_prefetched", default=None)


@dataclass(frozen=True)
class ResponseCachePolicy:
    name: str
    ttl_seconds: int
    negative_ttl_seconds: int


AI_TECHNICIAN_CACHE_POLICY = ResponseCachePolicy(
    name="ai-technician",
    ttl_seconds=settings.agent_ai_technician_cache_ttl_seconds,
    negative_ttl_seconds=settings.agent_negative_cache_ttl_seconds,
)
FARMER_CACHE_POLICY = ResponseCachePolicy(
    name="farmer",
    ttl_seconds=settings.agent_farmer_cache_ttl_seconds,
    negative_ttl_seconds=settings.agent_negative_cache_ttl_seconds,
)
ANIMAL_CACHE_POLICY = ResponseCachePolicy(
    name="animal",
    ttl_seconds=settings.agent_animal_cache_ttl_seconds,
    negative_ttl_seconds=settings.agent_negative_cache_ttl_seconds,
)
CVCC_CACHE_POLICY = ResponseCachePolicy(
    name="cvcc",
    ttl_seconds=settings.agent_cvcc_cache_ttl_seconds,
    negative_ttl_seconds=settings.agent_negative_cache_ttl_seconds,
)
BANAS_CACHE_POLICY = ResponseCachePolicy(
    name="banas-visits",
    ttl_seconds=settings.agent_banas_cache_ttl_seconds,
    negative_ttl_seconds=settings.agent_negative_cache_ttl_seconds,
)


def _cache_key(policy: ResponseCachePolicy, identity: Mapping[str, object]) -> str:
    material = json.dumps(
        identity,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
        default=str,
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return f"{policy.name}:{digest}"


async def _discard_invalid_entry(key: str) -> None:
    try:
        await cache.delete(key, namespace=_CACHE_NAMESPACE)
    except Exception as exc:
        logger.warning("Agent response cache cleanup failed for %s: %s", key, exc)


@asynccontextmanager
async def prefetched(entries: Iterable[tuple[ResponseCachePolicy, Mapping[str, object]]]) -> AsyncIterator[None]:
    """Read many entries in one MGET for the get_or_load calls made inside the block.

    A per-item asyncio.gather of get_or_load otherwise sends all its GETs at once,
    each on its own pooled Redis connection. Inside the block a prefetched key is
    served from memory (once); misses and other keys behave as before.
    """
    keys = list(dict.fromkeys(_cache_key(policy, identity) for policy, identity in entries))
    store: dict[str, Any] = {}
    if keys:
        try:
            store = dict(zip(keys, await cache.multi_get(keys, namespace=_CACHE_NAMESPACE)))
        except Exception as exc:
            logger.warning("Agent response cache prefetch failed: %s", exc)
    token = _prefetched.set(store)
    try:
        yield
    finally:
        _prefetched.reset(token)


async def get_or_load(
    *,
    policy: ResponseCachePolicy,
    identity: Mapping[str, object],
    loader: Callable[[], Awaitable[T]],
    encode: Callable[[T], Any],
    decode: Callable[[Any], T],
    is_negative: Callable[[T], bool],
    force_refresh: bool = False,
) -> T:
    """Return a validated cached response or load and cache a fresh success.

    ``force_refresh`` bypasses the read but still replaces the entry after a
    successful live call.  Exceptions from ``loader`` propagate and therefore
    can never become cached responses.
    """
    value, _ = await get_or_load_timed(
        policy=policy,
        identity=identity,
        loader=loader,
        encode=encode,
        decode=decode,
        is_negative=is_negative,
        force_refresh=force_refresh,
    )
    return value


async def get_or_load_timed(
    *,
    policy: ResponseCachePolicy,
    identity: Mapping[str, object],
    loader: Callable[[], Awaitable[T]],
    encode: Callable[[T], Any],
    decode: Callable[[Any], T],
    is_negative: Callable[[T], bool],
    force_refresh: bool = False,
) -> tuple[T, str | None]:
    """get_or_load, plus when the response was fetched (issue 598).

    The stamp is written with the entry, so a cache hit reports the age of the
    cached response, not of the read. Entries cached before stamps existed
    report None.
    """
    key = _cache_key(policy, identity)
    if not force_refresh:
        store = _prefetched.get()
        try:
            if store is not None and key in store:
                cached = store.pop(key)
            else:
                cached = await cache.get(key, namespace=_CACHE_NAMESPACE)
        except Exception as exc:
            logger.warning("Agent response cache read failed for %s: %s", policy.name, exc)
        else:
            if cached is not None:
                try:
                    if not isinstance(cached, dict) or cached.get("version") != _CACHE_VERSION:
                        raise ValueError("unsupported cache envelope")
                    return decode(cached["value"]), cached.get("fetchedAt")
                except Exception as exc:
                    logger.warning(
                        "Ignoring invalid %s response cache entry: %s",
                        policy.name,
                        exc,
                    )
                    await _discard_invalid_entry(key)

    value = await loader()
    fetched_at = datetime.now(timezone.utc).isoformat()
    ttl = policy.negative_ttl_seconds if is_negative(value) else policy.ttl_seconds
    try:
        await cache.set(
            key,
            {"version": _CACHE_VERSION, "value": encode(value), "fetchedAt": fetched_at},
            ttl=ttl,
            namespace=_CACHE_NAMESPACE,
        )
    except Exception as exc:
        logger.warning("Agent response cache write failed for %s: %s", policy.name, exc)
    return value, fetched_at
