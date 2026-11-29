"""Whether a step's failed tier attempts mean its tiers were down.

Moderation fails open on an outage and closed on anything else, and it looks
at every attempt, not just the last: "self-hosted tier timed out, then the
managed key ran out of budget" is an outage even though the last error alone
(a LiteLLM 400) classifies as unknown.
"""

from app.llm_core.execution import BREAKER_EVIDENCE, FallbackReason, classify

OUTAGE = "outage"
BAD_OUTPUT = "bad_output"
OTHER = "other"


def _status(exc: BaseException):
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status


def failure_kind(exc: BaseException) -> str:
    """``outage`` for a tier being down: timeout, connection, 5xx, 429 (rate or
    spend limit), OOM, or a gateway key out of budget (LiteLLM answers a 4xx
    whose message names the budget, e.g. "Budget has been exceeded",
    "ExceededTokenBudget"). ``bad_output`` for output that failed validation.
    ``other`` for the rest."""
    reason = classify(exc)
    if reason in BREAKER_EVIDENCE:
        return OUTAGE
    if reason is FallbackReason.BAD_OUTPUT:
        return BAD_OUTPUT
    status = _status(exc)
    if isinstance(status, int) and 400 <= status < 500 and "budget" in str(exc).lower():
        return OUTAGE
    return OTHER


def tiers_were_down(kinds: list[str]) -> bool:
    """At least one attempt failed as an outage and none on bad output."""
    return OUTAGE in kinds and BAD_OUTPUT not in kinds
