"""Every way a streamed agent turn can end must give its pooled connection back.

A real pydantic-ai agent on the factory's httpx client streams from a local
fake OpenAI-compatible server. After each abandon path the test reads the same
pool numbers as the ``llm_http_pool_connections`` gauge
(``factory.http_pool_stats``) and expects no connection to that server still
checked out. A connection that stays ``in_use`` is the 11-29 leak: the engine
closes its side, the socket sits in CLOSE_WAIT, and once the pool is full every
OSS request waits for a slot and falls back to the managed tier.

Local only: the server listens on 127.0.0.1 on a free port.
"""

import asyncio
import gc
import json
import time
from contextlib import aclosing

import anyio
import pytest
from pydantic_ai import Agent

from app.llm_core import execution
from app.llm_core.config_model import PipelineConfig
from app.llm_core.factory import http_pool_stats

AGENT = Agent(output_type=str)


def _sse(text):
    body = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "fake",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": text},
                         "finish_reason": None}]}
    data = f"data: {json.dumps(body)}\n\n".encode()
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"


async def _serve(reader, writer, accepted):
    """``MODE=stall`` in the prompt: headers, then silence. Otherwise a long
    answer, ``MODE=slow`` 10 ms per chunk, else as fast as the socket takes it."""
    accepted.append(1)
    try:
        head = await reader.readuntil(b"\r\n\r\n")
        length = next(int(line.split(b":")[1]) for line in head.split(b"\r\n")
                      if line.lower().startswith(b"content-length:"))
        prompt = await reader.readexactly(length)
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
                     b"transfer-encoding: chunked\r\n\r\n")
        if b"MODE=stall" in prompt:
            await asyncio.sleep(30)
        gap = 0.01 if b"MODE=slow" in prompt else 0
        for i in range(300):
            writer.write(_sse(f"w{i} "))
            await writer.drain()
            await asyncio.sleep(gap)
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    finally:
        writer.close()


def _context(port, ttft_ms=None):
    tier = {"provider": "vllm", "model": "fake", "endpoint": f"http://127.0.0.1:{port}/v1",
            "api_key_env": "POOL_TEST_FAKE_KEY", "ttft_ms": ttft_ms}
    config = PipelineConfig(fallback_enabled=True, profiles=[
        {"name": "oss", "weight": 100, "steps": {"agent": {"tiers": [tier]}}}])
    return execution.ExecutionContext(session_id="pool-test", config=config, profile_name="oss")


def _stream(ctx, mode):
    return ctx.stream(AGENT, f"MODE={mode} hello", message_history=[], deps=None, new_messages=[])


async def _in_use(origin, wait=2.0):
    """Connections to ``origin`` still checked out once the turn has had ``wait``
    seconds (and the garbage collector) to give them back."""
    end = time.monotonic() + wait
    while True:
        gc.collect()
        await asyncio.sleep(0.02)
        busy = http_pool_stats().get((origin, "in_use"), 0)
        if busy == 0 or time.monotonic() > end:
            return busy


async def disconnect(ctx):
    """The client hangs up mid-answer: Starlette cancels the response's task
    group while the turn waits for the model's next chunk."""
    got = anyio.Event()

    async def consume():
        async for _ in _stream(ctx, "slow"):
            got.set()

    async with anyio.create_task_group() as tg:
        tg.start_soon(consume)
        await got.wait()
        tg.cancel_scope.cancel()


async def ttft_deadline(ctx):
    """The model sends headers and no first token; the first-event deadline fires."""
    with pytest.raises(TimeoutError):
        async for _ in _stream(ctx, "stall"):
            pass


async def gate_decline(ctx):
    """The turn's gate refuses after the first chunk and closes the stream
    (chat ``_gate_first_chunk``)."""
    stream = _stream(ctx, "fast")
    await stream.__anext__()
    await asyncio.sleep(0.05)
    await stream.aclose()


async def sink_failure(ctx):
    """The sink fails mid-answer. Like chat's ``_stream_to_client`` it reads the
    stream with a plain ``async for``, so only the caller's ``aclosing`` on the
    sink runs; the agent stream itself is left for the garbage collector."""
    async def sink(english):
        async for _ in english:
            await asyncio.sleep(0.01)
            raise RuntimeError("sink failed")
        yield ""

    with pytest.raises(RuntimeError):
        async with aclosing(sink(_stream(ctx, "fast"))) as out:
            async for _ in out:
                pass


async def producer_ahead(ctx):
    """A slow caller (a phone, a translation batch) is cancelled while the model
    is ahead of it, and drops the stream without closing it."""
    first = asyncio.Event()

    async def consume():
        async for _ in _stream(ctx, "fast"):
            first.set()
            await asyncio.sleep(10)

    task = asyncio.create_task(consume())
    await first.wait()
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("path", [disconnect, ttft_deadline, gate_decline, sink_failure,
                                  producer_ahead], ids=lambda p: p.__name__)
def test_abandoned_stream_releases_pooled_connection(monkeypatch, path):
    monkeypatch.setenv("POOL_TEST_FAKE_KEY", "local-fake")
    monkeypatch.setattr(execution, "emit", lambda event: None)

    async def run():
        accepted = []
        server = await asyncio.start_server(
            lambda r, w: _serve(r, w, accepted), "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            await path(_context(port, ttft_ms=300 if path is ttft_deadline else 5000))
            return len(accepted), await _in_use(f"127.0.0.1:{port}")
        finally:
            server.close()

    accepted, in_use = asyncio.run(run())
    assert accepted == 1
    assert in_use == 0
