"""http_request_duration_seconds ends at the response's last byte: a Starlette
BackgroundTask that runs after it (chat suggestions, voice tasks) is not request time."""

import asyncio

from fastapi import BackgroundTasks, FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from app import metrics


def test_background_task_not_counted_as_request_time(monkeypatch):
    seen = []
    monkeypatch.setattr(metrics, "observe_request", lambda scope, status, s: seen.append((status, s)))

    app = FastAPI()
    app.add_middleware(metrics.RequestMetricsMiddleware)

    async def slow_background():
        await asyncio.sleep(1.0)

    @app.get("/stream")
    async def stream(background_tasks: BackgroundTasks):
        async def body():
            yield b"a"
            await asyncio.sleep(0.3)
            yield b"b"

        background_tasks.add_task(slow_background)
        return StreamingResponse(body(), background=background_tasks)

    @app.get("/boom")
    async def boom():
        raise RuntimeError("boom")

    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/stream").content == b"ab"
        assert client.get("/boom").status_code == 500

    (status, seconds), (boom_status, _) = seen
    assert status == 200 and 0.3 <= seconds < 0.9
    assert boom_status == 500
