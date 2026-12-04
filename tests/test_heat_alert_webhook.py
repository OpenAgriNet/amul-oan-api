"""Partner heat-alert webhook: the failure modes that would cost a farmer an alert
or send them one twice.

The real ``get_webhook_session`` runs against a fake DB that keeps Postgres's
transaction semantics (uncommitted rows vanish on rollback or close) and keys
``ON CONFLICT`` on the columns the statement names. The WhatsApp API is a fake
``httpx.AsyncClient`` and the mobile lookup a dict by Pashu Aadhaar. No Postgres or network.
"""
import asyncio
import os
import re
import uuid
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from app.config import settings
from app.core import webhook_db
from app.routers import webhooks
from app.services import heat_alert_call, whatsapp_heat_alert
from app.tasks import webhook_cleanup_worker as cleanup
from main import app

TOKEN = "test-webhook-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
PAYLOAD = {
    "alertID": "111",
    "deviceid": "DEV-1",
    "tag no": "T-1",
    "Pashuaadhar No": "PA-1",
    "alert_type": "Amber",
    "notification_type": "HEAT",
    "AI Window start_time": "2026-10-17T09:40:39.000Z",
    "AI Window end_time": "2026-10-17T21:40:39.000Z",
    "timestamp": "2026-10-17T09:40:39.000Z",
    # The partner's number: stored, never messaged or rung.
    "farmer_contact": "9000000009",
    "booking_url": "https://booking.example.test/heat/abc",
}


class _FakeDB:
    def __init__(self):
        self.rows = {}
        self.deletes = []
        self.updates = []

    def session(self):
        return _FakeSession(self)


class _FakeSession:
    def __init__(self, db):
        self.db = db
        self.pending = {}

    async def execute(self, stmt):
        compiled = stmt.compile(dialect=postgresql.dialect())
        sql, params = str(compiled), compiled.params
        if sql.startswith("INSERT"):
            columns = re.search(r"ON CONFLICT \(([^)]*)\) DO NOTHING", sql).group(1).split(", ")
            key = tuple(params[c] for c in columns)
            if key in self.db.rows or key in self.pending:
                return _Result(None)
            row = (uuid.uuid4(), params["received_at"])
            self.pending[key] = row
            return _Result(row)
        if sql.startswith("SELECT"):
            wanted = (params["alert_id_1"], params["farmer_contact_1"])
            return _Result(next((row for key, row in self.db.rows.items() if key == wanted), None))
        if sql.startswith("UPDATE"):
            self.db.updates.append(params)
            return _Result(None)
        self.db.deletes.append(compiled)
        return _Result(None, rowcount=0)

    async def commit(self):
        self.db.rows.update(self.pending)
        self.pending.clear()

    async def rollback(self):
        self.pending.clear()

    async def close(self):
        self.pending.clear()


class _Result:
    def __init__(self, row, rowcount=1):
        self._row = row
        self.rowcount = rowcount

    def first(self):
        return self._row


class _FakeWhatsApp:
    """Stands in for httpx.AsyncClient; answers each POST from a queue."""

    def __init__(self):
        self.posts = []
        self.replies = []

    def __call__(self, **_kwargs):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, headers, json):
        self.posts.append({"url": url, "headers": headers, "json": json})
        status, body = self.replies.pop(0) if self.replies else (200, {"success": True, "messageUuid": "m-1"})
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))


MOBILES = {"PA-1": "9000000001", "PA-2": "9000000002"}


@pytest.fixture
def wired(monkeypatch):
    db, whatsapp = _FakeDB(), _FakeWhatsApp()

    async def lookup(pashuaadhar_no):
        return MOBILES.get(pashuaadhar_no)

    monkeypatch.setattr(heat_alert_call, "farmer_mobile", lookup)
    monkeypatch.setattr(settings, "webhook_shared_token", TOKEN)
    monkeypatch.setattr(settings, "webhook_db_url", "postgresql+asyncpg://fake/db")
    monkeypatch.setattr(settings, "sarlaben_whatsapp_api_key", "test-api-key")
    monkeypatch.setattr(webhook_db, "_get_sessionmaker", lambda: db.session)
    monkeypatch.setattr(whatsapp_heat_alert.httpx, "AsyncClient", whatsapp)
    return TestClient(app), db, whatsapp


def test_a_partner_retry_is_accepted_without_a_second_whatsapp(wired):
    client, db, whatsapp = wired

    first = client.post("/api/webhooks/alerts", json=PAYLOAD, headers=AUTH)
    retry = client.post("/api/webhooks/alerts", json=PAYLOAD, headers=AUTH)

    assert first.status_code == retry.status_code == 202
    assert retry.json()["id"] == first.json()["id"]
    assert len(whatsapp.posts) == 1
    assert whatsapp.posts[0]["url"] == "https://comm.amul.in/sarlaben/api/whatsapp/heat-alert"
    assert whatsapp.posts[0]["json"] == {
        "mobile": "9000000001",
        "animalNo": "PA-1",
        "tagNo": "T-1",
        "bookingLink": "https://booking.example.test/heat/abc",
    }

    # The idempotency key is the (alert, farmer) pair: another row on the same alert is sent,
    # to the mobile its animal is registered to.
    other = client.post(
        "/api/webhooks/alerts", json={**PAYLOAD, "farmer_contact": "9000000008", "Pashuaadhar No": "PA-2"}, headers=AUTH
    )
    assert other.status_code == 202
    assert [p["json"]["mobile"] for p in whatsapp.posts] == ["9000000001", "9000000002"]
    assert len(db.rows) == 2


def test_whatsapp_goes_to_the_looked_up_mobile_and_nowhere_without_one(wired, monkeypatch):
    """The partner's farmer_contact is never messaged: no registered mobile, no WhatsApp."""
    client, db, whatsapp = wired
    scheduled = []
    monkeypatch.setattr(webhooks.heat_alert_call, "enabled", lambda: True)
    monkeypatch.setattr(webhooks.heat_alert_call, "schedule", lambda rid, due: scheduled.append(rid))

    found = client.post("/api/webhooks/alerts", json=PAYLOAD, headers=AUTH)
    assert found.status_code == 202
    assert [p["json"]["mobile"] for p in whatsapp.posts] == ["9000000001"]
    assert db.updates == [{"farmer_mobile": "9000000001", "id_1": uuid.UUID(found.json()["id"])}]

    unknown = client.post("/api/webhooks/alerts", json={**PAYLOAD, "alertID": "113", "Pashuaadhar No": "PA-9"}, headers=AUTH)

    async def down(pashuaadhar_no):
        raise heat_alert_call.MobileLookupFailed("ReadTimeout")

    monkeypatch.setattr(heat_alert_call, "farmer_mobile", down)
    failed = client.post("/api/webhooks/alerts", json={**PAYLOAD, "alertID": "114"}, headers=AUTH)

    # Both are stored and their calls scheduled (the call asks again); neither is messaged.
    assert unknown.status_code == failed.status_code == 202
    assert len(db.rows) == 3 and len(scheduled) == 3
    assert len(whatsapp.posts) == 1 and len(db.updates) == 1

    # In a test phase (HEAT_ALERT_CALL_ONLY_NUMBERS set) an unlisted registered farmer gets no WhatsApp either.
    monkeypatch.setattr(heat_alert_call, "farmer_mobile", lambda pa: _found(MOBILES.get(pa)))
    monkeypatch.setattr(settings, "heat_alert_call_only_numbers", "9000000009")
    unlisted = client.post("/api/webhooks/alerts", json={**PAYLOAD, "alertID": "115"}, headers=AUTH)
    assert unlisted.status_code == 202 and len(whatsapp.posts) == 1
    monkeypatch.setattr(settings, "heat_alert_call_only_numbers", "9000000001")
    listed = client.post("/api/webhooks/alerts", json={**PAYLOAD, "alertID": "116"}, headers=AUTH)
    assert listed.status_code == 202 and [p["json"]["mobile"] for p in whatsapp.posts] == ["9000000001"] * 2


async def _found(mobile):
    return mobile


def test_auth_fails_closed(wired, monkeypatch):
    client, db, whatsapp = wired

    assert client.post("/api/webhooks/alerts", json=PAYLOAD).status_code == 401
    assert client.post("/api/webhooks/alerts", json=PAYLOAD, headers={"Authorization": "Bearer nope"}).status_code == 401

    monkeypatch.setattr(settings, "webhook_shared_token", None)
    unset = client.post("/api/webhooks/alerts", json=PAYLOAD, headers=AUTH)
    assert unset.status_code == 503
    assert unset.json() == {"detail": "Webhook auth is not configured"}
    assert db.rows == {} and whatsapp.posts == []


def test_a_failed_whatsapp_send_still_stores_the_alert_and_schedules_the_call(wired, monkeypatch):
    client, db, whatsapp = wired
    scheduled = []
    monkeypatch.setattr(webhooks.heat_alert_call, "enabled", lambda: True)
    monkeypatch.setattr(webhooks.heat_alert_call, "schedule", lambda rid, due: scheduled.append(rid))
    whatsapp.replies.append((500, {"error": "down"}))

    failed = client.post("/api/webhooks/alerts", json=PAYLOAD, headers=AUTH)

    assert failed.status_code == 202
    assert len(db.rows) == 1
    assert [str(r) for r in scheduled] == [failed.json()["id"]]

    # A partner retry is the same alert: no second row, no second call, no second WhatsApp.
    retry = client.post("/api/webhooks/alerts", json=PAYLOAD, headers=AUTH)
    assert retry.status_code == 202 and retry.json()["id"] == failed.json()["id"]
    assert len(whatsapp.posts) == 1 and len(db.rows) == 1 and len(scheduled) == 1


def test_without_webhook_db_url_the_route_refuses_and_no_worker_starts(wired, monkeypatch):
    client, _db, whatsapp = wired
    monkeypatch.setattr(settings, "webhook_db_url", None)

    resp = client.post("/api/webhooks/alerts", json=PAYLOAD, headers=AUTH)
    asyncio.run(cleanup.start_webhook_cleanup_worker())

    assert resp.status_code == 503
    assert resp.json() == {"detail": "Webhook persistence DB is not configured"}
    assert whatsapp.posts == []
    assert cleanup._worker_task is None


def test_cleanup_deletes_only_rows_past_retention(wired, monkeypatch):
    _client, db, _whatsapp = wired
    monkeypatch.setattr(settings, "webhook_retention_hours", 24)

    asyncio.run(cleanup._cleanup_once())

    (compiled,) = db.deletes
    assert "WHERE heat_alert_webhook_events.received_at < %(received_at_1)s" in str(compiled)
    cutoff = compiled.params["received_at_1"]
    assert abs(cutoff - (datetime.now(timezone.utc) - timedelta(hours=24))) < timedelta(seconds=5)
