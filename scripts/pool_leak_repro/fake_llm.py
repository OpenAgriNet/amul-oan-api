"""Tiny OpenAI-compatible fake for the pool-leak repro. Local only.

Behaviour is picked per request by a ``MODE=<name>`` marker anywhere in the
request body (the prompt), so every scenario shares one client and pool:

* ``fast``           headers, a few SSE chunks, [DONE] (or one JSON body if stream=false)
* ``long``           headers, 400 chunks 5 ms apart (a long answer)
* ``stall-first``    headers, then nothing (a pre-first-token hang)
* ``stall-headers``  nothing at all

Like nginx in front of vLLM, the server closes its side of a connection when it
sits idle in keep-alive for ``--idle-close`` seconds, or when a response makes
no progress for ``--stall-close`` seconds. A client that never closes its side
then holds that socket in CLOSE_WAIT.

    python scripts/pool_leak_repro/fake_llm.py --port 18601
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time


MODES = ("stall-headers", "stall-first", "long")


def _chunk(text: str | None, finish: str | None = None) -> bytes:
    delta = {"role": "assistant", "content": text} if text is not None else {}
    body = {
        "id": "chatcmpl-fake",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "fake",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(body)}\n\n".encode()


async def _write_chunked(writer: asyncio.StreamWriter, data: bytes) -> None:
    writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
    await writer.drain()


async def _respond(writer, body: dict, stall_close: float, always_fast: bool) -> bool:
    """Write one response. Returns False when the connection must close."""
    text = json.dumps(body)
    mode = "fast" if always_fast else next((m for m in MODES if f"MODE={m}" in text), "fast")
    stream = bool(body.get("stream"))
    if mode == "stall-headers":
        await asyncio.sleep(stall_close)
        return False
    if not stream:
        if mode != "fast":
            await asyncio.sleep(stall_close)
            return False
        payload = json.dumps({
            "id": "chatcmpl-fake", "object": "chat.completion", "created": int(time.time()),
            "model": "fake",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }).encode()
        writer.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n"
            + f"content-length: {len(payload)}\r\n\r\n".encode() + payload
        )
        await writer.drain()
        return True
    writer.write(
        b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
        b"transfer-encoding: chunked\r\n\r\n"
    )
    await writer.drain()
    if mode == "stall-first":
        await asyncio.sleep(stall_close)
        return False
    n, gap = (400, 0.005) if mode == "long" else (3, 0.0)
    for i in range(n):
        await _write_chunked(writer, _chunk(f"w{i} "))
        if gap:
            await asyncio.sleep(gap)
    await _write_chunked(writer, _chunk(None, "stop"))
    await _write_chunked(writer, b"data: [DONE]\n\n")
    writer.write(b"0\r\n\r\n")
    await writer.drain()
    return True


async def _handle(reader, writer, idle_close: float, stall_close: float, always_fast: bool) -> None:
    try:
        while True:
            try:
                head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), idle_close)
            except (asyncio.TimeoutError, asyncio.IncompleteReadError):
                return
            length = 0
            for line in head.decode("latin-1").split("\r\n")[1:]:
                if line.lower().startswith("content-length:"):
                    length = int(line.split(":", 1)[1])
            raw = await reader.readexactly(length) if length else b"{}"
            if not await _respond(writer, json.loads(raw or b"{}"), stall_close, always_fast):
                return
    except (ConnectionError, asyncio.IncompleteReadError):
        return
    finally:
        writer.close()


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--idle-close", type=float, default=3.0)
    p.add_argument("--stall-close", type=float, default=4.0)
    p.add_argument("--always-fast", action="store_true", help="ignore MODE= (managed tier)")
    a = p.parse_args()
    server = await asyncio.start_server(
        lambda r, w: _handle(r, w, a.idle_close, a.stall_close, a.always_fast), "127.0.0.1", a.port
    )
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
