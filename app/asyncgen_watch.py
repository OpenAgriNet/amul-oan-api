"""Log an async generator the loop has to finalize while it is still mid-await.

Its ``aclose()`` then fails with "asynchronous generator is already running"
in a task nobody awaits ("Task exception was never retrieved"), which names no
generator. This logs where each one was suspended: code locations only, never
locals or values.
"""

import logging
import sys

logger = logging.getLogger(__name__)


def _where(agen, depth: int = 6) -> str:
    out, obj = [], agen
    for _ in range(depth):
        frame = next((getattr(obj, a) for a in ("ag_frame", "cr_frame", "gi_frame") if getattr(obj, a, None)), None)
        if frame is None:
            out.append(type(obj).__name__)
            break
        out.append(f"{frame.f_code.co_filename}:{frame.f_lineno}")
        obj = next((getattr(obj, a) for a in ("ag_await", "cr_await", "gi_yieldfrom") if getattr(obj, a, None)), None)
        if obj is None:
            break
    return " -> ".join(out)


def install() -> None:
    """Wrap the running loop's async-generator finalizer (asyncio or uvloop).

    Call from inside the running loop: it covers generators first iterated after."""
    original = sys.get_asyncgen_hooks()
    if original.finalizer is None:
        return

    def finalizer(agen) -> None:
        try:
            if agen.ag_running:
                logger.warning(
                    "async generator finalized while running: %s at %s", agen.__qualname__, _where(agen),
                    extra={"event": "asyncgen_finalized_running"},
                )
        except Exception:
            pass
        original.finalizer(agen)

    sys.set_asyncgen_hooks(firstiter=original.firstiter, finalizer=finalizer)
