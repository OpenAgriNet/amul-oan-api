"""One JSON object per log line on stdout, no PII.

Fields: ts, level, service, env, event, msg, logger, request_id, session_id,
turn_id, trace_id, surface, step, route, plus, on every warn/error line,
error_type, fingerprint, outcome and duration_ms (null when unknown). Ids come
from ``app.log_context``; a call site adds its own keys with ``extra={...}``
(``event``, ``step``, ``outcome``, ``error_type``, ``duration_ms``, counts).

Levels: ``LOG_LEVEL`` (default WARNING in production, INFO elsewhere).
``LOG_FORMAT=text`` gives one readable line per record for local runs.

The formatter also masks phone numbers, JWTs, bearer tokens and ``token=``
values in every string it writes, as a net under the call sites.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from typing import Any

from app import log_context

SERVICE = "amul-oan-api"

# ── masking ──────────────────────────────────────────────────────────────────
_MASKS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*"), "<jwt>"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+"), "Bearer <redacted>"),
    (
        re.compile(r"(?i)\b(token|access_token|id_token|refresh_token|api_key|apikey|password|secret)=([^&\s\"',;]+)"),
        r"\1=<redacted>",
    ),
    # 10-digit Indian mobile, with or without +91 / 91; not inside a longer id.
    (re.compile(r"(?<![0-9A-Za-z])(?:\+?91[-\s]?)?[6-9]\d{9}(?![0-9A-Za-z])"), "<phone>"),
    # Aadhaar-like 12-digit ids (also 4-4-4 spaced).
    (re.compile(r"(?<![0-9A-Za-z])\d{4}[\s-]?\d{4}[\s-]?\d{4}(?![0-9A-Za-z])"), "<id12>"),
)


def mask(text: str) -> str:
    for pattern, repl in _MASKS:
        text = pattern.sub(repl, text)
    return text


# ── fingerprint / event ──────────────────────────────────────────────────────
_FP_SUBS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"https?://\S+"), "<url>"),
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<uuid>"),
    (re.compile(r"\b[0-9a-fA-F]{16,}\b"), "<hex>"),
    (re.compile(r"\b\d+(?:\.\d+)?\b"), "<n>"),
    (re.compile(r"'[^']*'|\"[^\"]*\""), "<s>"),
)
_EVENT_CUT = re.compile(r" - |[%{=:;(\[]")
_NON_WORD = re.compile(r"[^a-z0-9]+")


def fingerprint(logger_name: str, template: str) -> str:
    """The message template with variable parts collapsed, so one failure type
    is one fingerprint however its values differ."""
    text = template
    for pattern, repl in _FP_SUBS:
        text = pattern.sub(repl, text)
    return f"{logger_name}: {' '.join(text.split())[:160]}"


def event_name(template: str) -> str:
    """A snake_case name from the start of the message template."""
    head = _EVENT_CUT.split(template, 1)[0].lower()
    name = "_".join(_NON_WORD.sub(" ", head).split()[:6])
    return name[:60].rstrip("_") or "log"


# ── formatter ────────────────────────────────────────────────────────────────
_LEVELS = {"WARNING": "warn", "CRITICAL": "error", "FATAL": "error"}
_STD_ATTRS = frozenset(
    vars(logging.LogRecord("", 0, "", 0, "", None, None)).keys()
    | {"message", "asctime", "taskName", "color_message"}  # uvicorn's ANSI copy of msg
)
_MAX_MSG = 2000
_MAX_STACK = 8000


def _clip(text: str, limit: int = _MAX_MSG) -> str:
    """Head and tail of a long text (a traceback logged as a message names its
    exception on the last line), clipped BEFORE masking, which is per-char work."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]} ...[{len(text) - limit} chars]... {text[-half:]}"


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        return mask(_clip(value))
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value[:50]]
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in list(value.items())[:50]}
    return mask(_clip(str(value)))


class JsonFormatter(logging.Formatter):
    def __init__(self, env: str) -> None:
        super().__init__()
        self.env = env

    def _template(self, record: logging.LogRecord) -> str:
        return record.msg if isinstance(record.msg, str) else str(record.msg)

    def fields(self, record: logging.LogRecord) -> dict[str, Any]:
        template = self._template(record)
        extra = {k: v for k, v in record.__dict__.items() if k not in _STD_ATTRS and not k.startswith("_")}
        ctx = log_context.snapshot()
        level = _LEVELS.get(record.levelname, record.levelname.lower())
        out: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds").replace(
                "+00:00", "Z"
            ),
            "level": level,
            "service": SERVICE,
            "env": self.env,
            "event": extra.pop("event", None) or event_name(template),
            "msg": mask(_clip(record.getMessage())),
            "logger": record.name,
            "request_id": ctx["request_id"],
            "session_id": extra.pop("session_id", None) or ctx["session_id"],
            "turn_id": extra.pop("turn_id", None) or ctx["turn_id"],
            "trace_id": extra.pop("trace_id", None) or ctx["trace_id"],
            "surface": extra.pop("surface", None) or ctx["surface"],
            "step": extra.pop("step", None) or record.name,
            "route": ctx["route"],
        }
        if record.levelno >= logging.WARNING:
            exc_type = record.exc_info[0] if record.exc_info and record.exc_info[0] else None
            out["error_type"] = extra.pop("error_type", None) or (exc_type.__name__ if exc_type else None)
            out["fingerprint"] = extra.pop("fingerprint", None) or fingerprint(record.name, template)
            default_outcome = "error" if record.levelno >= logging.ERROR else (
                "degraded" if record.levelno >= logging.WARNING else None
            )
            out["outcome"] = extra.pop("outcome", None) or default_outcome
            duration = extra.pop("duration_ms", None)
            out["duration_ms"] = int(duration) if isinstance(duration, (int, float)) else ctx["elapsed_ms"]
        for key, value in extra.items():
            out.setdefault(key, _clean(value))
        if record.exc_info and record.exc_info[0] is not None:
            stack = "".join(traceback.format_exception(*record.exc_info))
            out["stack"] = mask(stack[-_MAX_STACK:])
        elif record.stack_info:
            out["stack"] = mask(record.stack_info[-_MAX_STACK:])
        return out

    def format(self, record: logging.LogRecord) -> str:
        try:
            return json.dumps(self.fields(record), ensure_ascii=False, default=str)
        except Exception as exc:  # never lose the line to a formatting bug
            return json.dumps(
                {"level": "error", "service": SERVICE, "event": "log_format_failed", "logger": record.name,
                 "error_type": type(exc).__name__}
            )


class TextFormatter(JsonFormatter):
    """LOG_FORMAT=text: ``ts level logger event msg key=value...`` for local runs."""

    def format(self, record: logging.LogRecord) -> str:
        f = self.fields(record)
        head = f"{f.pop('ts')} {f.pop('level'):5} {f.pop('logger')} {f.pop('event')}: {f.pop('msg')}"
        stack = f.pop("stack", None)
        for k in ("service", "env", "step"):
            f.pop(k, None)
        tail = " ".join(f"{k}={v}" for k, v in f.items() if v is not None)
        return f"{head} {tail}" + (f"\n{stack}" if stack else "")


# ── setup ────────────────────────────────────────────────────────────────────
# Loggers whose INFO lines carry URLs or bodies (httpx logs every request URL).
_QUIET = ("httpx", "httpcore", "urllib3", "openai", "anthropic", "apscheduler", "hpack", "multipart", "botocore")


class _DropDuplicateAsgiError(logging.Filter):
    """RequestLogMiddleware logs an unhandled exception with the request's ids;
    uvicorn's own "Exception in ASGI application" line would repeat it without them."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (isinstance(record.msg, str) and record.msg.startswith("Exception in ASGI application"))


def resolve_level(log_level: str | None, environment: str) -> int:
    name = (log_level or ("WARNING" if environment == "production" else "INFO")).upper()
    level = logging.getLevelName(name)
    return level if isinstance(level, int) else logging.INFO


def configure(log_level: str | None, log_format: str | None, environment: str) -> None:
    """Route every logger (ours, uvicorn's, libraries') through one stdout
    handler with the JSON formatter. Safe to call more than once."""
    env = {"production": "prod", "development": "dev", "": "dev"}.get(environment or "", environment)
    formatter: logging.Formatter = TextFormatter(env) if (log_format or "").lower() == "text" else JsonFormatter(env)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler._amul_json = True  # type: ignore[attr-defined]
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, "_amul_json", False):
            root.removeHandler(h)
    root.addHandler(handler)
    root.setLevel(resolve_level(log_level, environment))
    for name in ("uvicorn", "uvicorn.error"):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.propagate = True
        lg.setLevel(logging.NOTSET)
    logging.getLogger("uvicorn.error").addFilter(_DropDuplicateAsgiError())
    # Replaced by RequestLogMiddleware: uvicorn's line has the client IP and the
    # raw query string.
    access = logging.getLogger("uvicorn.access")
    access.handlers.clear()
    access.propagate = False
    access.disabled = True
    for name in _QUIET:
        logging.getLogger(name).setLevel(max(logging.WARNING, root.level))


# ── rate-limited logging ─────────────────────────────────────────────────────
_last: dict[str, tuple[float, int]] = {}


def log_every(logger: logging.Logger, level: int, key: str, interval_s: float, msg: str, *args, **kwargs) -> None:
    """Log at most once per ``interval_s`` for ``key``; the next line carries
    ``suppressed`` = how many were skipped in between."""
    now = time.monotonic()
    last, skipped = _last.get(key, (0.0, 0))
    if last and now - last < interval_s:
        _last[key] = (last, skipped + 1)
        return
    _last[key] = (now, 0)
    extra = dict(kwargs.pop("extra", None) or {})
    if skipped:
        extra["suppressed"] = skipped
    logger.log(level, msg, *args, extra=extra, **kwargs)


# ── request middleware ───────────────────────────────────────────────────────
_UNLOGGED = ("/api/health/", "/metrics", "/favicon.ico")
_access_logger = logging.getLogger("app.access")


def _already_logged(error: BaseException) -> bool:
    """True when the turn already logged this exception (run_turn marks it)."""
    if getattr(error, "_amul_logged", False):
        return True
    inner = getattr(error, "exceptions", None)
    return bool(inner) and all(_already_logged(e) for e in inner)


class RequestLogMiddleware:
    """Pure ASGI (streaming-safe). Binds the request id (``X-Request-ID`` or a
    new one) for every log line in the request, returns it as ``X-Request-ID``,
    and writes one ``http_request`` line (info; error for a 5xx or an exception).
    Health probes and /metrics are not logged."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        header = None
        for k, v in scope.get("headers") or ():
            if k == b"x-request-id":
                header = v.decode("latin-1")
                break
        rid = log_context.start_request(header, scope)
        start = time.perf_counter()
        status = 500
        rid_bytes = rid.encode("latin-1")

        async def _send(message):
            nonlocal status
            if message.get("type") == "http.response.start":
                status = message.get("status", 500)
                headers = list(message.get("headers") or [])
                headers.append((b"x-request-id", rid_bytes))
                message = {**message, "headers": headers}
            await send(message)

        path = scope.get("path", "")
        error: BaseException | None = None
        try:
            await self.app(scope, receive, _send)
        except BaseException as exc:
            error = exc
            raise
        finally:
            route = getattr(scope.get("route"), "path", None) or "unmatched"
            if not path.startswith(_UNLOGGED):
                self._log(scope, route, status, start, error)

    @staticmethod
    def _log(scope, route, status, start, error) -> None:
        try:
            duration = int((time.perf_counter() - start) * 1000)
            fields = {"method": scope.get("method"), "status": status, "duration_ms": duration, "step": route}
            if error is not None and _already_logged(error):
                return
            if error is not None and not isinstance(error, (GeneratorExit,)) and type(error).__name__ != "CancelledError":
                _access_logger.error(
                    "request failed", exc_info=(type(error), error, error.__traceback__),
                    extra={**fields, "event": "http_request_failed", "outcome": "error"},
                )
            elif status >= 500:
                _access_logger.error(
                    "request returned %s", status,
                    extra={**fields, "event": "http_request_failed", "outcome": "error", "error_type": f"http_{status}"},
                )
            else:
                _access_logger.info(
                    "request", extra={**fields, "event": "http_request",
                                      "outcome": "success" if status < 400 else "rejected"},
                )
        except Exception:
            pass
