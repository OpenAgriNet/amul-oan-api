"""The collar call and WhatsApp reach the farmer only on the mobile Amul Pashudhan registers
for the alert's animal (GetFarmerMobileByTagNo), never on the partner's farmer_contact."""
import asyncio
import os
import uuid
from types import SimpleNamespace

from datetime import datetime, timedelta, timezone

import httpx
import pytest

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from app.services import heat_alert_call as hac

PARTNER = "9000000009"  # the alert's farmer_contact: must never be dialled
REGISTERED = "9000000001"


class _FakeClient:
    """Stands in for httpx.AsyncClient: one GET, answered with ``reply`` (a Response or an exception)."""

    def __init__(self, reply):
        self.reply, self.gets = reply, []

    def __call__(self, **_kwargs):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url, params, headers):
        self.gets.append({"url": url, "params": params, "headers": headers})
        if isinstance(self.reply, Exception):
            raise self.reply
        status, body = self.reply
        request = httpx.Request("GET", url)
        if body is None:
            return httpx.Response(status, request=request)
        if isinstance(body, str):
            return httpx.Response(status, text=body, request=request)
        return httpx.Response(status, json=body, request=request)


def _lookup(monkeypatch, reply, token="t0ken"):
    client = _FakeClient(reply)
    monkeypatch.setattr(hac.httpx, "AsyncClient", client)
    monkeypatch.setattr(hac, "get_config_value", lambda name: token if name == "PASHUGPT_TOKEN" else None)
    return client


def test_the_lookup_sends_the_pashu_aadhaar_and_returns_ten_digits(monkeypatch):
    body = {"societyCode": "0135", "farmerCode": "0172", "farmerName": "x", "farmerMobileNo": "+91 90000 00001"}
    client = _lookup(monkeypatch, (200, body))

    assert asyncio.run(hac.farmer_mobile(" 106546692042 ")) == REGISTERED
    [get] = client.gets
    assert get["url"].endswith("/GetFarmerMobileByTagNo")
    assert get["params"] == {"tagNo": "106546692042"}
    assert get["headers"]["Authorization"] == "Bearer t0ken"
    assert get["headers"]["Cookie"] == "SERVERID=APPSRV01"


@pytest.mark.parametrize("reply", [
    (200, {"farmerMobileNo": ""}), (200, {"farmerMobileNo": None}), (200, {"farmerMobileNo": "12345"}),
    (200, {}), (200, []), (204, None), (404, {"message": "not found"}), (400, "bad tag"),
])
def test_an_answer_without_a_usable_mobile_is_none(monkeypatch, reply):
    _lookup(monkeypatch, reply)
    assert asyncio.run(hac.farmer_mobile("106546692042")) is None


@pytest.mark.parametrize("reply", [
    httpx.ReadTimeout("slow"), httpx.ConnectError("down"), (500, "oops"), (503, None), (401, None), (408, None),
    (429, None),
    (200, "<html>"),
])
def test_no_answer_raises_so_the_call_can_retry(monkeypatch, reply):
    _lookup(monkeypatch, reply)
    with pytest.raises(hac.MobileLookupFailed):
        asyncio.run(hac.farmer_mobile("106546692042"))


def test_no_pashu_aadhaar_asks_nothing_and_no_token_fails(monkeypatch):
    client = _lookup(monkeypatch, (200, {"farmerMobileNo": REGISTERED}))
    assert asyncio.run(hac.farmer_mobile("  ")) is None
    _lookup(monkeypatch, (200, {"farmerMobileNo": REGISTERED}), token="")
    with pytest.raises(hac.MobileLookupFailed):
        asyncio.run(hac.farmer_mobile("106546692042"))
    assert client.gets == []


def _call(monkeypatch, lookup, only="", retries=0, stored=None, window_end=None, store_fails=False):
    """Run call_farmer on an alert whose partner contact is PARTNER; return dials, records, reschedules."""
    dialled, recorded, scheduled = [], [], []
    event = SimpleNamespace(id="e", alert_id="a1", pashuaadhar_no="106546692042", tag_no="1", farmer_contact=PARTNER,
                            farmer_mobile=stored, ai_window_end_at=window_end)

    async def claim(event_id):
        return event

    async def no_ticket(event):
        return False

    async def no_account(event):
        return None

    async def no_species(event, account):
        return ""

    async def initiate_call(agent_id, to_number, args):
        dialled.append(to_number)
        return "call-uuid"

    async def record(event_id, **values):
        if store_fails and "farmer_mobile" in values:
            raise RuntimeError("db down")
        recorded.append(values)

    monkeypatch.setattr(hac, "_claim", claim)
    monkeypatch.setattr(hac, "farmer_mobile", lookup)
    monkeypatch.setattr(hac, "_has_pending_ticket", no_ticket)
    monkeypatch.setattr(hac, "_account", no_account)
    monkeypatch.setattr(hac, "_species", no_species)
    monkeypatch.setattr(hac.outbound_call, "initiate_call", initiate_call)
    monkeypatch.setattr(hac, "_record", record)
    monkeypatch.setattr(hac, "schedule", lambda *a: scheduled.append(a))
    monkeypatch.setattr(hac.settings, "heat_alert_call_only_numbers", only)
    asyncio.run(hac.call_farmer(uuid.uuid4(), retries))
    return dialled, recorded, scheduled


async def _registered(pashuaadhar_no):
    return REGISTERED


async def _none(pashuaadhar_no):
    return None


async def _down(pashuaadhar_no):
    raise hac.MobileLookupFailed("ReadTimeout")


async def _raise(exc):
    raise exc


def test_the_call_rings_the_looked_up_mobile_and_keeps_it(monkeypatch):
    dialled, recorded, _ = _call(monkeypatch, _registered)
    assert dialled == [REGISTERED]
    assert recorded == [{"farmer_mobile": REGISTERED}, {"outbound_call_uuid": "call-uuid"}]


def test_a_mobile_kept_at_ingest_is_rung_without_asking_again(monkeypatch):
    dialled, recorded, _ = _call(monkeypatch, _down, stored=REGISTERED)
    assert dialled == [REGISTERED]
    assert recorded == [{"outbound_call_uuid": "call-uuid"}]


def test_no_registered_mobile_rings_no_one(monkeypatch):
    """Never falls back to the partner's farmer_contact."""
    dialled, recorded, scheduled = _call(monkeypatch, _none)
    assert dialled == [] and scheduled == []
    assert recorded == [{"call_error": "mobile_not_found"}]


def test_a_failed_lookup_rings_no_one_and_is_tried_again_while_retries_last(monkeypatch):
    dialled, recorded, scheduled = _call(monkeypatch, _down)
    assert dialled == []
    assert recorded == [{"called": False, "call_error": "mobile_lookup_failed"}]
    [(_, _due, retries)] = scheduled
    assert retries == 1

    dialled, _, scheduled = _call(monkeypatch, _down, retries=hac._RETRIES)
    assert dialled == [] and scheduled == []


def test_with_an_ai_window_a_failed_lookup_is_retried_until_it_closes_without_using_dial_retries(monkeypatch):
    """The claim refuses a row past its window end, so the window, not the counter, ends the retries."""
    window_end = datetime.now(timezone.utc) + timedelta(hours=6)
    dialled, recorded, scheduled = _call(monkeypatch, _down, retries=hac._RETRIES, window_end=window_end)
    assert dialled == []
    [(_, _due, retries)] = scheduled
    assert retries == hac._RETRIES


@pytest.mark.parametrize("lookup,store_fails", [(_registered, True), (lambda pa: _raise(RuntimeError("bug")), False)])
def test_an_unexpected_error_after_the_claim_releases_it_and_retries(monkeypatch, lookup, store_fails):
    """Not left claimed with no reason, where neither a retry nor a restart would ever ring it."""
    dialled, recorded, scheduled = _call(monkeypatch, lookup, store_fails=store_fails)
    assert dialled == []
    assert recorded == [{"called": False, "call_error": "mobile_lookup_failed"}]
    assert len(scheduled) == 1


def test_the_allowlist_checks_the_looked_up_mobile_not_the_partner_contact(monkeypatch):
    dialled, recorded, _ = _call(monkeypatch, _registered, only=PARTNER)
    assert dialled == []
    assert recorded == [{"farmer_mobile": REGISTERED}, {"call_error": "not_in_only_numbers"}]

    dialled, _, _ = _call(monkeypatch, _registered, only=REGISTERED)
    assert dialled == [REGISTERED]


def test_the_account_comes_from_the_looked_up_mobile(monkeypatch):
    asked = []

    async def farmers(mobile):
        asked.append(mobile)
        return None

    monkeypatch.setattr(hac, "fetch_authenticated_farmers", farmers)
    monkeypatch.setattr(hac, "authenticated_accounts", lambda envelope: [])
    event = SimpleNamespace(union_code="", society_code="0958", farmer_code="0172", farmer_contact=PARTNER,
                            farmer_mobile=REGISTERED)
    asyncio.run(hac._account(event))
    assert asked == [REGISTERED]


def test_ingest_keeps_nothing_and_says_why_when_the_lookup_fails(monkeypatch, caplog):
    recorded = []

    async def record(event_id, **values):
        recorded.append(values)

    monkeypatch.setattr(hac, "_record", record)
    monkeypatch.setattr(hac, "farmer_mobile", _down)
    assert asyncio.run(hac.store_farmer_mobile(uuid.uuid4(), "106546692042")) is None
    assert recorded == []
    assert "reason=mobile_lookup_failed:ReadTimeout" in caplog.text

    monkeypatch.setattr(hac, "farmer_mobile", _registered)
    assert asyncio.run(hac.store_farmer_mobile(uuid.uuid4(), "106546692042")) == REGISTERED
    assert recorded == [{"farmer_mobile": REGISTERED}]
