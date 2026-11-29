"""One JSON line per record, no PII, and every turn that ends without an answer is seen."""
import json
import logging
import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import log_context, logging_setup, metrics
from app.services import chat as chat_service


def _line(level, msg, *args, exc_info=None, **extra):
    record = logging.LogRecord("app.x", level, "", 0, msg, args, exc_info)
    record.__dict__.update(extra)
    return json.loads(logging_setup.JsonFormatter("prod").format(record))


def test_a_warning_carries_its_turn_and_no_phone_or_token():
    log_context.start_request("req-1")
    log_context.begin_turn("chat", "sess-1", turn_id="turn-1")
    line = _line(logging.WARNING, "lookup failed for %s with token=%s", "+91 9876543210", "eyJabcdef.ghijkl.mnop")

    assert {k: line[k] for k in ("level", "request_id", "session_id", "turn_id", "surface", "outcome")} == {
        "level": "warn", "request_id": "req-1", "session_id": "sess-1", "turn_id": "turn-1",
        "surface": "chat", "outcome": "degraded",
    }
    assert "9876543210" not in line["msg"] and "eyJ" not in line["msg"]
    assert line["fingerprint"] == "app.x: lookup failed for %s with token=%s"
    assert {"error_type", "duration_ms", "step", "event"} <= line.keys()


def test_turn_end_counts_and_logs_each_way_a_turn_can_fail(monkeypatch):
    counted, logged = [], []
    monkeypatch.setattr(metrics, "record_turn_outcome", lambda *a: counted.append(a))
    monkeypatch.setattr(chat_service.logger, "log", lambda *a, **k: None)
    monkeypatch.setattr(chat_service.logger, "warning", lambda *a, **k: logged.append(k["extra"]["error_type"]))
    monkeypatch.setattr(chat_service.logger, "error", lambda *a, **k: logged.append(k["extra"]["error_type"]))

    def end(outcome, answered, error=None, reason=""):
        state = log_context.begin_turn("chat", "s")
        log_context.set_turn_reason(reason)
        chat_service._log_turn_end(state, outcome, answered, error)

    end("success", True)
    end("cancelled", False)
    end("error", True, RuntimeError("cut"))
    end("success", False)
    end("success", True, reason="all_tiers_failed")
    end("moderation_rejected", True)

    assert counted == [
        ("chat", "success", ""),
        ("chat", "cancelled", "client_disconnect"),
        ("chat", "error", "stream_error"),
        ("chat", "error", "empty_answer"),
        ("chat", "error", "all_tiers_failed"),
        ("chat", "success", ""),
    ]
    assert logged == ["client_disconnect", "RuntimeError", "empty_answer", "all_tiers_failed"]


def test_request_id_is_kept_returned_and_sent_onward():
    seen = {}
    app = FastAPI()
    app.add_middleware(logging_setup.RequestLogMiddleware)

    @app.get("/x")
    def x():
        seen.update(log_context.outbound_headers())
        return {}

    response = TestClient(app).get("/x", headers={"X-Request-ID": "abc-123"})
    assert response.headers["x-request-id"] == "abc-123"
    assert seen == {"X-Request-ID": "abc-123"}
    # Not a plain token: replaced, never echoed.
    response = TestClient(app).get("/x", headers={"X-Request-ID": "bad id"})
    assert response.headers["x-request-id"] != "bad id" and len(response.headers["x-request-id"]) == 32


def test_a_real_turn_is_counted_once_and_an_empty_one_as_a_failure(monkeypatch):
    from tests.test_chat_turn_contract import _drive

    counted = []
    monkeypatch.setattr(metrics, "record_turn_outcome", lambda *a: counted.append(a))
    _drive(monkeypatch, source_lang="en", target_lang="en")
    _drive(monkeypatch, agent_text="", source_lang="en", target_lang="en")
    assert counted == [("chat", "success", ""), ("chat", "error", "empty_answer")]
