"""Prometheus metrics for the unified LLM pipeline (routing / overflow / health).

Answers the operational question the compact Langfuse trace cannot: *"what share
of traffic is being served by the managed (gpt-5.1) tier right now?"* — the exact
number needed in week 1 and during a GPU-outage failover. Every hook site
(``fallback.emit``/``_record_served``, ``health`` breaker transitions,
``concurrency`` reorders) already fires at the right moment; this module is the
sink they were missing.

Design constraints:
- **Never break boot or a request.** ``prometheus_client`` is an OPTIONAL import;
  when it is absent every ``record_*`` / ``set_*`` call is a silent no-op and
  ``render()`` returns an explanatory comment. This keeps the module safe to ship
  before the dependency lands in every environment.
- **Never raise from a telemetry call.** Each recorder swallows its own errors —
  a metrics bug must never take down a farmer's turn.
- Its own ``CollectorRegistry`` (not the global default) so the ``/metrics``
  endpoint exposes exactly these series and nothing the process imports elsewhere.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import re
import socket
import sys
import tempfile
import time

from app.config import settings

logger = logging.getLogger(__name__)

# Multi-worker aggregation: uvicorn/gunicorn with >1 worker gives each process its
# OWN in-process registry, so a /metrics scrape hits only one worker and undercounts.
# When PROMETHEUS_MULTIPROC_DIR is set, prometheus_client writes metrics to that
# shared dir and render() aggregates across all workers via a MultiProcessCollector.
# Leave it UNSET for single-worker deployments (simple in-process registry). Set it
# (e.g. /tmp/prom_multiproc, a fresh dir per container) whenever workers > 1.
_MULTIPROC_DIR = settings.prometheus_multiproc_dir

# prometheus_client chooses its process-local or mmap-backed value class when it
# is imported. Validate the directory, and reflect settings loaded from .env into
# os.environ, before that choice is made. If setup fails, removing both supported
# spellings makes the import below select normal in-process metrics.
if _MULTIPROC_DIR:
    try:
        os.makedirs(_MULTIPROC_DIR, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=_MULTIPROC_DIR):
            pass
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = _MULTIPROC_DIR
    except OSError as exc:
        logger.warning(
            "Could not initialize PROMETHEUS_MULTIPROC_DIR=%s: %s; "
            "using in-process metrics",
            _MULTIPROC_DIR,
            exc,
        )
        os.environ.pop("PROMETHEUS_MULTIPROC_DIR", None)
        os.environ.pop("prometheus_multiproc_dir", None)
        _MULTIPROC_DIR = None

try:  # optional dependency — the pipeline runs fine without it (no-op mode)
    from prometheus_client import (
        CollectorRegistry,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
        CONTENT_TYPE_LATEST,
    )
    from prometheus_client.core import GaugeMetricFamily

    _ENABLED = True
    if _MULTIPROC_DIR:
        from prometheus_client import multiprocess as _multiprocess
except Exception:  # pragma: no cover - exercised only where the lib is absent
    _ENABLED = False
    _MULTIPROC_DIR = None
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"


def _s(v: object) -> str:
    """Coerce a label value to a bounded string (None -> "none")."""
    if v is None:
        return "none"
    return str(v)


if _ENABLED:
    # In multiproc mode, metrics MUST NOT bind a custom registry — the library
    # collects them from PROMETHEUS_MULTIPROC_DIR and render() aggregates. In
    # single-process mode they live on our own dedicated registry.
    if _MULTIPROC_DIR:
        REGISTRY = None
        _reg_kw: dict = {}
    else:
        REGISTRY = CollectorRegistry()
        _reg_kw = {"registry": REGISTRY}

    # Which tier actually served a step (incremented where fallback commits/returns).
    # kind = "oss" for self-hosted providers, otherwise "managed";
    # provider/model identify the concrete route.
    _served_total = Counter(
        "llm_served_total",
        "Turns served, by surface, step and the tier that actually served them.",
        ["surface", "step", "kind", "provider", "model"],
        **_reg_kw,
    )
    # Every classified failure the fallback engine emits (fallbacks AND terminals).
    _fallback_total = Counter(
        "llm_fallback_total",
        "Classified overflow/fallback events by surface, step, reason and outcome.",
        ["surface", "step", "reason", "fell_back", "committed"],
        **_reg_kw,
    )
    # Per-endpoint circuit-breaker state: 0 closed, 1 half-open, 2 open.
    # ``livemax`` so a scrape reflects the worst (most-open) live worker; a dead
    # worker's value is dropped by ``_reap_dead_workers``.
    _breaker_state = Gauge(
        "llm_health_breaker_state",
        "Per-endpoint health breaker state (0=closed, 1=half_open, 2=open).",
        ["endpoint"],
        multiprocess_mode="livemax",
        **_reg_kw,
    )
    # Concurrency-gauge deprioritizations (a saturated vLLM tier pushed back).
    _deprioritized_total = Counter(
        "llm_concurrency_deprioritized_total",
        "Times a saturated vLLM tier was deprioritized by the concurrency gauge.",
        ["step"],
        **_reg_kw,
    )
    # Last-scraped in-flight (running+waiting) request count per vLLM endpoint.
    _inflight = Gauge(
        "llm_concurrency_inflight",
        "Last-scraped in-flight (running+waiting) requests per vLLM endpoint.",
        ["endpoint"],
        multiprocess_mode="livemax",
        **_reg_kw,
    )
    # Pooled HTTP connections of the cached LLM clients (app/llm_core/factory.py),
    # by origin host:port and in_use/idle, summed over live workers. Each worker
    # samples its own pools every POOL_SAMPLE_SECONDS (start_pool_sampler).
    _pool_connections = Gauge(
        "llm_http_pool_connections",
        "Pooled HTTP connections of the cached LLM clients, by origin and state.",
        ["origin", "state"],
        multiprocess_mode="livesum",
        **_reg_kw,
    )
    # Request latency and status per route template (RequestMetricsMiddleware).
    _request_seconds = Histogram(
        "http_request_duration_seconds",
        "HTTP request duration (to the end of the response body) by route, method and status class.",
        ["route", "method", "status"],
        buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60),
        **_reg_kw,
    )

    # How each chat/voice turn ended (run_turn's exit, plus the reply paths that
    # answer with a "facing difficulties" line). A stream that ends without a
    # completed answer is still HTTP 200, so this is the turn failure rate.
    _turn_outcome_total = Counter(
        "turn_outcome_total",
        "Chat/voice turns by surface, outcome (success|error|cancelled) and reason.",
        ["surface", "outcome", "reason"],
        **_reg_kw,
    )

_BREAKER_STATE_CODES = {"closed": 0, "half_open": 1, "half-open": 1, "open": 2}


def record_served(
    step: object, kind: object, provider: object, model: object, surface: object = None
) -> None:
    """A step was served by ``kind`` (self-hosted/managed) route.

    Call at the point the walker commits/returns a result (``_record_served`` sites).
    The aggregate ``managed``-share over this counter is the system's core KPI."""
    if not _ENABLED:
        return
    try:
        _served_total.labels(_s(surface), _s(step), _s(kind), _s(provider), _s(model)).inc()
    except Exception:
        pass


def record_fallback(
    step: object, reason: object, fell_back: object, committed: object, surface: object = None
) -> None:
    """A classified failure was emitted (mirror of ``fallback.emit``).

    ``fell_back`` True = moved to the next tier; ``committed`` True = failure after
    the stream had already yielded (post-commit, not fallbackable). A
    ``fell_back="false"`` event is a step that errored for the caller."""
    if not _ENABLED:
        return
    try:
        _fallback_total.labels(
            _s(surface), _s(step), _s(reason), _s(bool(fell_back)).lower(), _s(bool(committed)).lower()
        ).inc()
    except Exception:
        pass


_TURN_SURFACES = frozenset({"chat", "voice"})
_TURN_OUTCOMES = frozenset({"success", "error", "cancelled"})
_TURN_REASONS = frozenset(
    {
        "",
        "client_disconnect",
        "empty_answer",
        "stream_error",
        "moderation_failed",
        "all_tiers_failed",
        "budget_exceeded",
    }
)


def record_turn_outcome(surface: str, outcome: str, reason: str = "") -> None:
    """Count one turn's end in ``turn_outcome_total``. Unknown label values
    become "other" so the label set stays bounded. Never raises."""
    if not _ENABLED:
        return
    try:
        _turn_outcome_total.labels(
            surface if surface in _TURN_SURFACES else "other",
            outcome if outcome in _TURN_OUTCOMES else "other",
            reason if reason in _TURN_REASONS else "other",
        ).inc()
    except Exception:
        pass


def set_breaker_state(endpoint: object, state: object) -> None:
    """Publish a per-endpoint breaker transition (closed/half_open/open)."""
    if not _ENABLED:
        return
    try:
        code = _BREAKER_STATE_CODES.get(_s(state).lower().replace(" ", "_"), 0)
        _breaker_state.labels(_s(endpoint)).set(code)
    except Exception:
        pass


def record_deprioritized(step: object) -> None:
    """A vLLM tier was deprioritized by the concurrency gauge for ``step``."""
    if not _ENABLED:
        return
    try:
        _deprioritized_total.labels(_s(step)).inc()
    except Exception:
        pass


def set_inflight(endpoint: object, value: object) -> None:
    """Publish the last-scraped in-flight request count for a vLLM endpoint."""
    if not _ENABLED:
        return
    try:
        _inflight.labels(_s(endpoint)).set(float(value))
    except Exception:
        pass


# ── sockets to the self-hosted endpoints, read at scrape time ────────────────
# The 11-29 pool leak showed up as CLOSE_WAIT sockets to the Gemma LB piling up
# in every pod. /proc/net/tcp is per network namespace, so any worker sees the
# whole pod's sockets: no cross-worker aggregation needed, no httpx internals.
_TCP_STATES = {
    "01": "ESTABLISHED", "02": "SYN_SENT", "03": "SYN_RECV", "04": "FIN_WAIT1",
    "05": "FIN_WAIT2", "06": "TIME_WAIT", "07": "CLOSE", "08": "CLOSE_WAIT",
    "09": "LAST_ACK", "0A": "LISTEN", "0B": "CLOSING", "0C": "NEW_SYN_RECV",
}
_ALWAYS_REPORTED_STATES = ("ESTABLISHED", "CLOSE_WAIT")
_PROC_NET_TCP = ("/proc/net/tcp", "/proc/net/tcp6")
_OSS_PROVIDERS = ("vllm", "translategemma")
_RESOLVE_TTL_S = 300.0
_resolved: dict[str, tuple[float, frozenset]] = {}


def _hex_ip(h: str) -> str:
    """A /proc/net/tcp address: 32-bit words printed in host byte order."""
    raw = b"".join(int(h[i:i + 8], 16).to_bytes(4, sys.byteorder) for i in range(0, len(h), 8))
    ip = ipaddress.ip_address(raw)
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return str(ip)


def parse_proc_net_tcp(text: str) -> list[tuple[str, int, str]]:
    """``(remote_ip, remote_port, state)`` per socket in a /proc/net/tcp{,6} dump.
    Malformed lines are skipped."""
    out = []
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            rem_ip, rem_port = parts[2].split(":")
            out.append((_hex_ip(rem_ip), int(rem_port, 16), _TCP_STATES.get(parts[3].upper(), parts[3])))
        except (ValueError, IndexError):
            continue
    return out


def tcp_state_counts(
    endpoints: dict[str, frozenset], texts: list[str]
) -> dict[tuple[str, str], int]:
    """Socket counts by ``(endpoint label, state)``; ``endpoints`` maps a label to
    its ``{(ip, port)}``. ESTABLISHED and CLOSE_WAIT are always present (0)."""
    by_addr: dict[tuple[str, int], str] = {}
    for label, addrs in endpoints.items():
        for addr in addrs:
            by_addr[addr] = label
    counts = {(label, st): 0 for label in endpoints for st in _ALWAYS_REPORTED_STATES}
    for text in texts:
        for ip, port, state in parse_proc_net_tcp(text):
            label = by_addr.get((ip, port))
            if label is not None:
                counts[(label, state)] = counts.get((label, state), 0) + 1
    return counts


def _resolve(host: str) -> frozenset:
    try:
        return frozenset([str(ipaddress.ip_address(host))])
    except ValueError:
        pass
    now = time.monotonic()
    hit = _resolved.get(host)
    if hit and hit[0] > now:
        return hit[1]
    try:
        ips = frozenset(str(ipaddress.ip_address(ai[4][0])) for ai in socket.getaddrinfo(host, None))
    except (OSError, ValueError):
        ips = frozenset()
    _resolved[host] = (now + _RESOLVE_TTL_S, ips)
    return ips


def _oss_endpoints() -> dict[str, frozenset]:
    """``host:port`` -> ``{(ip, port)}`` for every self-hosted tier of the loaded
    pipelines (all surfaces). Reads the published config only; never loads it."""
    from urllib.parse import urlsplit
    from app.llm_core import runtime

    configs = list(getattr(runtime, "PIPELINES", {}).values()) or [getattr(runtime, "PIPELINE", None)]
    tiers = []
    for cfg in configs:
        if cfg is None:
            continue
        steps = list(cfg.defaults.values())
        for profile in cfg.profiles:
            steps.extend(profile.steps.values())
        for step in steps:
            tiers.extend(step.tiers)
            gate = step.triggers.concurrency_gate
            if gate is not None and gate.overflow_tier is not None:
                tiers.append(gate.overflow_tier)
    out: dict[str, frozenset] = {}
    for tier in tiers:
        if _s(getattr(tier.provider, "value", tier.provider)) not in _OSS_PROVIDERS or not tier.endpoint:
            continue
        url = urlsplit(tier.endpoint)
        if not url.hostname:
            continue
        port = url.port or (443 if url.scheme == "https" else 80)
        label = f"{url.hostname}:{port}"
        if label not in out:
            out[label] = frozenset((ip, port) for ip in _resolve(url.hostname))
    return out


class _OssSocketCollector:
    """Scrape-time ``llm_oss_tcp_connections``; never raises."""

    def collect(self):
        family = GaugeMetricFamily(
            "llm_oss_tcp_connections",
            "This pod's TCP sockets to each self-hosted LLM endpoint, by state (from /proc/net/tcp).",
            labels=["endpoint", "state"],
        )
        try:
            texts = []
            for path in _PROC_NET_TCP:
                try:
                    with open(path) as fh:
                        texts.append(fh.read())
                except OSError:
                    continue
            for (label, state), n in sorted(tcp_state_counts(_oss_endpoints(), texts).items()):
                family.add_metric([label, state], n)
        except Exception as exc:
            logger.debug("oss socket metrics failed: %s", exc)
        yield family

    def describe(self):
        return []


# ── httpx pool stats of the cached LLM clients, sampled per worker ───────────
POOL_SAMPLE_SECONDS = 15.0
_pool_keys_seen: set = set()
_pool_task: "asyncio.Task | None" = None


def sample_http_pools() -> None:
    """Publish this worker's pool counts; origins that went away drop to 0."""
    if not _ENABLED:
        return
    try:
        from app.llm_core.factory import http_pool_stats

        counts = http_pool_stats()
        for key in _pool_keys_seen - set(counts):
            _pool_connections.labels(*key).set(0)
        for key, n in counts.items():
            _pool_connections.labels(*key).set(n)
        _pool_keys_seen.update(counts)
    except Exception as exc:
        logger.debug("pool metrics failed: %s", exc)


async def _pool_sampler() -> None:
    while True:
        sample_http_pools()
        await asyncio.sleep(POOL_SAMPLE_SECONDS)


async def start_pool_sampler() -> None:
    global _pool_task
    if _ENABLED and _pool_task is None:
        _pool_task = asyncio.create_task(_pool_sampler())


async def stop_pool_sampler() -> None:
    global _pool_task
    if _pool_task is not None:
        _pool_task.cancel()
        _pool_task = None


# ── request latency per route ─────────────────────────────────────────────────
_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"})


def observe_request(scope: dict, status: int, seconds: float) -> None:
    if not _ENABLED:
        return
    try:
        # The route template (``/api/chat/``), never the raw path: bounded labels.
        route = getattr(scope.get("route"), "path", None) or "unmatched"
        method = scope.get("method", "")
        _request_seconds.labels(
            route, method if method in _METHODS else "other", f"{int(status) // 100}xx"
        ).observe(seconds)
    except Exception:
        pass


class RequestMetricsMiddleware:
    """Pure ASGI (streaming-safe): times each HTTP request to the last byte of its
    body, so BackgroundTasks that run after the response are not counted. A request
    that raises or never sends a body is recorded when the app returns (5xx if no
    response started)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or not _ENABLED:
            await self.app(scope, receive, send)
            return
        start = time.perf_counter()
        status = 500
        recorded = False

        async def _send(message):
            nonlocal status, recorded
            kind = message.get("type")
            if kind == "http.response.start":
                status = message.get("status", 500)
            await send(message)
            if kind == "http.response.body" and not message.get("more_body", False) and not recorded:
                recorded = True
                observe_request(scope, status, time.perf_counter() - start)

        try:
            await self.app(scope, receive, _send)
        finally:
            if not recorded:
                recorded = True
                observe_request(scope, status, time.perf_counter() - start)


# ── exposition ────────────────────────────────────────────────────────────────
_PID_FILE = re.compile(r"_(\d+)\.db$")


def _reap_dead_workers() -> None:
    """Drop the live-gauge files of workers that are gone (uvicorn restarts a dead
    worker under a new pid). Counter/histogram files stay, so totals never go back."""
    try:
        pids = {int(m.group(1)) for f in os.listdir(_MULTIPROC_DIR) if (m := _PID_FILE.search(f))}
        for pid in pids - {os.getpid()}:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                _multiprocess.mark_process_dead(pid, _MULTIPROC_DIR)
            except PermissionError:
                pass
    except Exception as exc:
        logger.debug("multiproc reap failed: %s", exc)


if _ENABLED and REGISTRY is not None:
    REGISTRY.register(_OssSocketCollector())


def render() -> tuple[bytes, str]:
    """(_body_, _content_type_) for the ``GET /metrics`` endpoint."""
    if not _ENABLED:
        return (
            b"# prometheus_client not installed; llm_core metrics disabled.\n",
            CONTENT_TYPE_LATEST,
        )
    try:
        if _MULTIPROC_DIR:
            # Aggregate every worker's metrics from the shared dir into a fresh
            # registry (the documented multiprocess exposition pattern).
            _reap_dead_workers()
            reg = CollectorRegistry()
            _multiprocess.MultiProcessCollector(reg)
            reg.register(_OssSocketCollector())
            return generate_latest(reg), CONTENT_TYPE_LATEST
        return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
    except Exception:
        return b"# metrics render error\n", CONTENT_TYPE_LATEST


def enabled() -> bool:
    return _ENABLED
