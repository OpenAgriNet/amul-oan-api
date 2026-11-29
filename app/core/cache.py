"""
Core cache instance configuration using Redis and aiocache.

This module provides the cache instance that other parts of the application can use.
Uses enhanced Redis configuration with connection pooling and timeouts.
"""
import asyncio
import time
from enum import Enum

from aiocache import Cache
from aiocache.serializers import JsonSerializer
from redis.asyncio import BlockingConnectionPool, ConnectionPool, Redis
from redis.asyncio.retry import Retry
from redis.backoff import ExponentialWithJitterBackoff
from app.config import settings
from helpers.utils import get_logger

logger = get_logger(__name__)


class IdleClosingPool(BlockingConnectionPool):
    """Bounded pool that also closes connections left idle by a burst.

    redis-py pools never close a connection once it's back in the pool, so each
    worker held its busiest moment's connection count for the life of the pod.
    Here a command waits (up to ``timeout``, then ConnectionError) for a free connection once
    ``max_connections`` are out, and a connection unused for ``idle_timeout``
    seconds is closed on the next release.

    release() books the connection back in before its first await. The parent's
    release takes the condition lock first, so a task cancelled while waiting for
    that lock kept the connection counted as in use for good.
    """

    def __init__(self, *, idle_timeout: float, **kwargs):
        super().__init__(**kwargs)
        self.idle_timeout = idle_timeout

    async def release(self, connection):
        connection.amul_idle_since = time.monotonic()
        await ConnectionPool.release(self, connection)
        await self._close_idle()
        # A waiter registers in the same step as its failed check, so none is missed.
        if self._condition._waiters:
            await asyncio.shield(self._wake_waiter())

    async def _close_idle(self):
        cutoff = time.monotonic() - self.idle_timeout
        stale = [c for c in self._available_connections if getattr(c, "amul_idle_since", cutoff) < cutoff]
        for conn in stale:  # all out of the pool before the first await
            self._available_connections.remove(conn)
        for conn in stale:
            await conn.disconnect(nowait=True)

    async def _wake_waiter(self):
        async with self._condition:
            self._condition.notify()


def _pool_kwargs() -> dict:
    return {
        "idle_timeout": settings.redis_pool_idle_timeout_s,
        "timeout": settings.redis_pool_timeout_s,
        "health_check_interval": settings.redis_health_check_interval_s,
    }


cache = Cache(
    cache_class=Cache.REDIS, # pyright: ignore
    endpoint=settings.redis_host,
    port=settings.redis_port,
    db=settings.redis_db,
    password=settings.redis_password,
    connection_pool_class=IdleClosingPool,
    connection_pool_kwargs={"username": settings.redis_username, **_pool_kwargs()},
    serializer=JsonSerializer(),
    ttl=settings.default_cache_ttl,
    timeout=settings.redis_socket_timeout,
    pool_max_size=settings.redis_max_connections,
    key_builder=lambda key, namespace: f"{settings.redis_key_prefix}{namespace}:{key}" if namespace else f"{settings.redis_key_prefix}{key}",
)

# Raw async Redis client for operations aiocache doesn't expose: SET NX locks,
# set-based queues (SADD/SPOP), TTL/EXISTS. Used by the farmer SWR cache layer.
# Shares the same instance/db/prefix as `cache`. username and password pass
# through from settings; both None means no AUTH is sent. The one str-decoding
# client per process: scheme ingestion (chat and voice) reuses it.
redis_client = Redis.from_pool(
    IdleClosingPool(
        host=settings.redis_host,
        port=settings.redis_port,
        db=settings.redis_db,
        username=settings.redis_username,
        password=settings.redis_password,
        socket_connect_timeout=settings.redis_socket_connect_timeout,
        socket_timeout=settings.redis_socket_timeout,
        max_connections=settings.redis_max_connections,
        retry_on_timeout=settings.redis_retry_on_timeout,
        # Redis()'s default retry policy, which from_pool doesn't apply.
        retry=Retry(ExponentialWithJitterBackoff(base=1, cap=10), 3),
        decode_responses=True,
        **_pool_kwargs(),
    )
)


async def close_redis() -> None:
    """Close both pools at shutdown."""
    await cache.close()
    await redis_client.aclose()


def build_cache_key(key: str, namespace: str | None = None) -> str:
    if namespace:
        return f"{settings.redis_key_prefix}{namespace}:{key}"
    return f"{settings.redis_key_prefix}{key}"


logger.info(
    f"Cache configured with Redis at {settings.redis_host}:{settings.redis_port} "
    f"(DB: {settings.redis_db}, Prefix: {settings.redis_key_prefix}, "
    f"Max Connections: {settings.redis_max_connections})"
    + (" (password set)" if settings.redis_password else "")
)


class ReservationOutcome(str, Enum):
    """Result of attempting a reservation — three states, not two.

    ACQUIRED and UNGUARDED both mean "proceed", which is why a bool loses the
    distinction that matters: only ACQUIRED means we actually hold the key.
    Releasing after UNGUARDED deletes a key we never wrote — possibly an earlier
    successful booking's marker for the same session, voiding the guard for the
    rest of its TTL.
    """

    ACQUIRED = "acquired"    # we wrote the key; ours to release
    TAKEN = "taken"          # someone else holds it; refuse
    UNGUARDED = "unguarded"  # cache unavailable; fail open, but we own nothing


async def reserve(key: str, namespace: str, ttl: int) -> ReservationOutcome:
    """Atomically reserve a key (Redis SET NX), reporting genuine ownership.

    ACQUIRED if newly reserved, TAKEN if a reservation already exists, UNGUARDED
    on a cache error — a booking must not be blocked by a transient cache blip,
    so we still proceed, but without a key we are entitled to delete. Used to
    make side-effecting tools safe against concurrent duplicate submits +
    fallback re-runs across containers (shared Redis).
    """
    try:
        await cache.add(key, True, ttl=ttl, namespace=namespace)
        return ReservationOutcome.ACQUIRED
    except ValueError:
        return ReservationOutcome.TAKEN
    except Exception as e:  # cache unavailable -> fail-open on the guard
        logger.warning("Reservation add failed (%s:%s): %s; proceeding unguarded", namespace, key, str(e))
        return ReservationOutcome.UNGUARDED


async def try_reserve(key: str, namespace: str, ttl: int) -> bool:
    """Bool view of :func:`reserve`: True = proceed, False = already reserved.

    Prefer `reserve` in any caller that may release: only ACQUIRED entitles you
    to delete the key, and this view cannot tell you that.
    """
    return await reserve(key, namespace, ttl) is not ReservationOutcome.TAKEN


async def release_reservation(key: str, namespace: str) -> None:
    """Release a reservation so a genuine retry can proceed (e.g. the booking
    API call failed). Best-effort."""
    try:
        await cache.delete(key, namespace=namespace)
    except Exception as e:
        logger.warning("Reservation release failed (%s:%s): %s", namespace, key, str(e))
