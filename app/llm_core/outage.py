"""Whether a step's failed tier attempts mean its tiers were down.

Moderation fails open on an outage and closed on anything else, and it looks
at every attempt, not just the last: "self-hosted tier timed out, then the
managed key ran out of budget" is an outage even though the last error alone
(a LiteLLM 400) classifies as unknown.

A 4xx counts only by its status (408, 429) or, on a managed tier, LiteLLM's
budget error, never by words in its message: classify()'s keyword fallback
("connection", "refused", "oom" inside "room") would otherwise turn a plain
bad request into an outage.
"""

from app.llm_core.execution import BREAKER_EVIDENCE, FallbackReason, classify

OUTAGE = "outage"
BAD_OUTPUT = "bad_output"
OTHER = "other"

# LiteLLM's proxy answers a key, user or team over budget with a 400 whose error
# type is budget_exceeded and whose message carries one of these phrases.
_BUDGET_TYPE = "budget_exceeded"
_BUDGET_PHRASES = ("Budget has been exceeded!", "ExceededTokenBudget", "ExceededBudget")


def _status(exc: BaseException):
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status


def _error_body(exc: BaseException) -> dict:
    """The structured error: openai's ``body`` is the ``error`` object already,
    pydantic-ai's ModelHTTPError passes that on; a raw body nests it."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    return body if isinstance(body, dict) else {}


def budget_exceeded(exc: BaseException) -> bool:
    """LiteLLM's budget error, by its structured type or exact message phrase."""
    body = _error_body(exc)
    if _BUDGET_TYPE in (getattr(exc, "type", None), body.get("type")):
        return True
    message = str(body.get("message") or "")
    return any(phrase in message for phrase in _BUDGET_PHRASES)


def failure_kind(exc: BaseException, *, managed: bool) -> str:
    """``outage`` for a tier being down: timeout, connection, 5xx, 429 (rate or
    spend limit), OOM, or (on a managed tier) the gateway key out of budget.
    ``bad_output`` for output that failed validation. ``other`` for the rest,
    including any other 4xx."""
    status = _status(exc)
    if isinstance(status, int) and 400 <= status < 500:
        if status in (408, 429) or (managed and budget_exceeded(exc)):
            return OUTAGE
        return OTHER
    reason = classify(exc)
    if reason in BREAKER_EVIDENCE:
        return OUTAGE
    if reason is FallbackReason.BAD_OUTPUT:
        return BAD_OUTPUT
    return OTHER


def tiers_were_down(kinds: list[str]) -> bool:
    """At least one attempt failed as an outage and none on bad output."""
    return OUTAGE in kinds and BAD_OUTPUT not in kinds
