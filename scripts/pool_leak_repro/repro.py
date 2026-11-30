"""Drive the real llm_core execution paths against a local fake and count leaks.

Starts ``fake_llm.py`` twice on localhost (an OSS tier and a managed tier),
builds a PipelineConfig whose agent/moderation chains are [oss, managed] like
prod, and runs every abandon path in a loop: first-token deadline, a client
that hangs up mid-stream (aclose, anyio cancel, dropped reference), a caller
cancel before the first token, and the unary walker's timeout. After each
scenario it waits for the fake to close its side of stalled connections (as
nginx does) and prints the OSS pool state and the CLOSE_WAIT sockets.

    python scripts/pool_leak_repro/repro.py --loops 20

Nothing here talks to a shared or prod engine.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import anyio  # noqa: E402
from pydantic_ai import Agent  # noqa: E402

from app.llm_core import Step, execution  # noqa: E402
from app.llm_core.config_model import PipelineConfig, StepClientKind  # noqa: E402
from app.llm_core.factory import build_handle  # noqa: E402

OSS_PORT, MANAGED_PORT = 18601, 18602
IDLE_CLOSE, STALL_CLOSE = 2.0, 3.0
TIMEOUT_MS = 1500


def _tcp_states(port: int) -> dict[str, int]:
    """Client-side sockets to ``port`` by state, from /proc/net/tcp."""
    names = {"01": "ESTABLISHED", "08": "CLOSE_WAIT"}
    out = {"ESTABLISHED": 0, "CLOSE_WAIT": 0}
    with open("/proc/net/tcp") as f:
        for line in f.readlines()[1:]:
            cols = line.split()
            if cols[2].endswith(f":{port:04X}") and cols[3] in names:
                out[names[cols[3]]] += 1
    return out


def _pool(handle) -> str:
    client = getattr(handle, "client", handle)  # pydantic-ai model or raw AsyncOpenAI
    pool = client._client._transport._pool
    conns = pool.connections
    idle = sum(c.is_idle() for c in conns)
    return f"pool conns={len(conns)} idle={idle} busy={len(conns) - idle} requests={len(pool._requests)}"


def _config() -> PipelineConfig:
    def tiers(oss_label):
        return [
            {"provider": "vllm", "model": "fake", "endpoint": f"http://127.0.0.1:{OSS_PORT}/v1",
             "api_key_env": "REPRO_FAKE_KEY", "timeout_ms": TIMEOUT_MS, "label": oss_label},
            {"provider": "vllm", "admission": "managed", "model": "fake",
             "endpoint": f"http://127.0.0.1:{MANAGED_PORT}/v1", "api_key_env": "REPRO_FAKE_KEY",
             "timeout_ms": 20000, "label": "managed"},
        ]
    return PipelineConfig(
        fallback_enabled=True,
        profiles=[{"name": "oss", "weight": 100, "steps": {
            "agent": {"tiers": tiers("oss-agent")},
            "moderation": {"tiers": tiers("oss-moderation")},
            "post_translation": {"tiers": tiers("oss-post-translation")},
        }}],
    )


AGENT = Agent(output_type=str)


def _stream(ctx, mode: str):
    return ctx.stream(AGENT, f"MODE={mode} hello", message_history=[], deps=None, new_messages=[])


async def deadline(ctx, mode="stall-first"):
    """OSS never sends a first token: the TTFT deadline fires, managed serves."""
    out = [c async for c in _stream(ctx, mode)]
    assert out, "managed tier should have answered"


async def deadline_headers(ctx):
    await deadline(ctx, "stall-headers")


async def disconnect_aclose(ctx):
    """Client hangs up after two chunks; the turn generator is aclose()d."""
    gen = _stream(ctx, "long")
    for _ in range(2):
        await gen.__anext__()
    await asyncio.sleep(0.3)  # slower than the model, like a gate or a phone
    await gen.aclose()


async def disconnect_cancel(ctx):
    """Client hangs up after two chunks; Starlette cancels the task group."""
    got = anyio.Event()

    async def consume():
        n = 0
        async for _ in _stream(ctx, "long"):
            n += 1
            if n == 2:
                got.set()
                await asyncio.sleep(1)

    async with anyio.create_task_group() as tg:
        tg.start_soon(consume)
        await got.wait()
        await asyncio.sleep(0.3)
        tg.cancel_scope.cancel()


async def disconnect_drop(ctx):
    """Consumer stops iterating and drops the generator without closing it."""
    gen = _stream(ctx, "long")
    for _ in range(2):
        await gen.__anext__()
    await asyncio.sleep(0.3)
    del gen
    await asyncio.sleep(0.05)


async def cancel_before_first(ctx):
    """Caller goes away while OSS is still silent (before the deadline)."""
    task = asyncio.ensure_future(deadline(ctx))
    await asyncio.sleep(0.3)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


async def unary_timeout(ctx):
    """Non-streaming walker (moderation): OSS stalls, anyio.fail_after fires."""
    result = await ctx.run(Step.MODERATION, AGENT, "MODE=stall-first classify")
    assert result.output


async def translation_aclose(ctx):
    """Post-translation stream (raw OpenAI client): caller stops after two chunks."""
    from app.services.translation import translate_text_stream_fast
    gen = translate_text_stream_fast("MODE=long hello.", "english", "hindi", execution=ctx)
    for _ in range(2):
        await gen.__anext__()
    await asyncio.sleep(0.3)
    await gen.aclose()


SCENARIOS = [deadline, deadline_headers, disconnect_aclose, disconnect_cancel,
             disconnect_drop, cancel_before_first, unary_timeout, translation_aclose]


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--loops", type=int, default=20)
    p.add_argument("--only", nargs="*", help="scenario names to run")
    p.add_argument("--gc", action="store_true", help="force gc.collect() before counting")
    p.add_argument("--instrument", action="store_true",
                   help="Agent.instrument_all() with an OTel SDK provider, as prod does")
    a = p.parse_args()
    if a.instrument:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        trace.set_tracer_provider(TracerProvider())
        Agent.instrument_all()

    os.environ.setdefault("REPRO_FAKE_KEY", "local-fake")
    fake = Path(__file__).with_name("fake_llm.py")
    procs = [subprocess.Popen([sys.executable, str(fake), "--port", str(port),
                               "--idle-close", str(IDLE_CLOSE), "--stall-close", str(STALL_CLOSE),
                               *extra])
             for port, extra in ((OSS_PORT, []), (MANAGED_PORT, ["--always-fast"]))]
    try:
        await asyncio.sleep(1.0)
        config = _config()
        ctx = execution.ExecutionContext(session_id="repro", config=config, profile_name="oss")
        profile = config.profiles[0]
        agent_handle = build_handle(profile.steps[Step.AGENT].tiers[0], StepClientKind.AGENT)
        mod_handle = build_handle(profile.steps[Step.MODERATION].tiers[0], StepClientKind.AGENT)
        tr_handle = build_handle(profile.steps[Step.POST_TRANSLATION].tiers[0],
                                 StepClientKind.PRE_TRANSLATION)

        scenarios = [s for s in SCENARIOS if not a.only or s.__name__ in a.only]
        for scenario in scenarios:
            t0 = time.monotonic()
            for _ in range(a.loops):
                await scenario(ctx)
            busy_now = _pool(agent_handle)
            # Let the fake close stalled/idle connections, as nginx would.
            await asyncio.sleep(STALL_CLOSE + IDLE_CLOSE + 0.5)
            if a.gc:
                gc.collect()
                await asyncio.sleep(0.2)
            # One normal request on each OSS pool: an idle pooled socket the peer
            # closed is reaped on the next checkout, a leaked busy one is not.
            t1 = time.monotonic()
            [c async for c in _stream(ctx, "fast")]
            probe = time.monotonic() - t1  # > TIMEOUT_MS: OSS never answered, managed did
            await ctx.run(Step.MODERATION, AGENT, "fast")
            s = _tcp_states(OSS_PORT)
            print(f"{scenario.__name__:20s} x{a.loops} ({time.monotonic() - t0:4.1f}s): "
                  f"CLOSE_WAIT={s['CLOSE_WAIT']:3d} ESTABLISHED={s['ESTABLISHED']:3d} "
                  f"probe={probe:.2f}s | "
                  f"agent {_pool(agent_handle)} | moderation {_pool(mod_handle)} "
                  f"| translation {_pool(tr_handle)} "
                  f"| agent right after loop: {busy_now}", flush=True)
    finally:
        for proc in procs:
            proc.terminate()


if __name__ == "__main__":
    import logging
    logging.disable(logging.WARNING)
    asyncio.run(main())
