"""refresh_farmer_profile (agents/tools/farmer_profile.py): farmer profile and
AI technicians with freshness, for chat and voice (issue 598).

find_animals already tells the agent how old the animal records are, whether
a refresh is running and can fetch them again on request. This tool is the
same pattern for the farmer record and the technician list the herd tool's
refresh rides on: ages from the stamps the cache refresh writes, a refresh
joined or started under the farmer lock and waited on briefly, and the retry
wait the cache already keeps.

Self-contained like test_herd_tool.py: asyncio.run, in-memory Redis, stubbed
Beckn calls.
"""
import asyncio
import copy
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import agents.tools.farmer_cache as fc
import agents.tools.farmer_profile as profile
from agents.deps import FarmerContext
from agents.tools.beckn.amul import AITechnicianRecord
from agents.tools.farmer import FarmerFetchOutcome
from agents.tools.models.farmer_transport import FarmerDataEnvelope, FarmerRecord
from app.config import settings
from app.core.cache import build_cache_key

PHONE = "9876543210"
TECH_STAMP = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()


class _Redis:
    def __init__(self):
        self.kv, self.sets, self.hashes, self.ttls = {}, {}, {}, {}

    async def set(self, key, value, ex=None, nx=False):
        if nx and key in self.kv:
            return None
        self.kv[key] = value
        return True

    async def get(self, key):
        return self.kv.get(key)

    async def exists(self, key):
        return int(key in self.kv or key in self.hashes)

    async def delete(self, key):
        self.kv.pop(key, None)
        self.hashes.pop(key, None)

    async def ttl(self, key):
        return self.ttls.get(key, 3600)

    async def expire(self, key, seconds):
        return True

    async def hset(self, key, field, value):
        self.hashes.setdefault(key, {})[field] = value

    async def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    async def sadd(self, key, member):
        self.sets.setdefault(key, set()).add(member)

    async def spop(self, key, count):
        members = self.sets.get(key, set())
        return [members.pop() for _ in range(min(count, len(members)))]


class _Cache:
    def __init__(self, redis):
        self.redis = redis

    async def get(self, key, namespace=None):
        return copy.deepcopy(self.redis.kv.get(build_cache_key(key, namespace)))

    async def set(self, key, value, ttl=None, namespace=None):
        self.redis.kv[build_cache_key(key, namespace)] = copy.deepcopy(value)


class _Beckn:
    """Upstream now: a farmer record whose society can change, one technician."""

    def __init__(self):
        self.society = "Anand"
        self.farmer_calls = 0
        self.fail_technicians = False

    async def farmer(self, phone):
        self.farmer_calls += 1
        record = FarmerRecord.model_validate({
            "farmerName": "Ramesh", "farmerCode": "F1", "societyName": self.society,
            "societyCode": "S1", "unionCode": "U1", "tagNo": "102030401111",
        })
        return [record], FarmerFetchOutcome.FOUND

    async def technicians(self, **kwargs):
        if self.fail_technicians:
            raise RuntimeError("upstream down")
        return [AITechnicianRecord(userId="T1", fullName="Kiran Patel", mobileNumber="9000000001")]


@pytest.fixture
def profile_env(monkeypatch):
    redis = _Redis()
    cache = _Cache(redis)
    beckn = _Beckn()
    monkeypatch.setattr(fc, "redis_client", redis)
    monkeypatch.setattr(fc, "cache", cache)
    monkeypatch.setattr(fc, "fetch_farmer_info_with_outcome", beckn.farmer)
    monkeypatch.setattr(fc, "search_ai_technicians", beckn.technicians)
    monkeypatch.setattr(fc, "fetch_animal_profile", _no_animal)
    monkeypatch.setattr(settings, "voice_route_enabled", False)
    monkeypatch.setattr(profile, "WAIT_SECONDS", 0.5)
    monkeypatch.setattr(profile, "POLL_SECONDS", 0.01)
    return redis, cache, beckn


async def _no_animal(tag, **kwargs):
    raise AssertionError("animal records are find_animals' refresh, not this tool's")


def _store(redis, *, fetched_hours, technicians, tech_stamp, tech_failed=False):
    now = datetime.now(timezone.utc)
    envelope = FarmerDataEnvelope(
        farmers=[FarmerRecord.model_validate({
            "farmerName": "Ramesh", "farmerCode": "F1", "societyName": "Anand",
            "societyCode": "S1", "unionCode": "U1", "tagNo": "102030401111",
        })],
        aiTechnicians=[{
            "farmerName": "Ramesh", "farmerCode": "F1", "societyName": "Anand",
            "societyCode": "S1", "unionCode": "U1",
            "technicians": None if tech_failed else technicians,
            "techniciansLookupFailed": tech_failed,
            "lookupFailed": tech_failed,
        }],
        fetchedAt=(now - timedelta(hours=fetched_hours)).isoformat(),
        aiTechniciansFetchedAt=tech_stamp,
        source="api",
        lookupStatus="found",
    )
    redis.kv[build_cache_key(fc._cache_key(PHONE), fc.FARMER_CACHE_NAMESPACE)] = envelope.model_dump()
    return envelope.fetchedAt


def _ctx():
    return SimpleNamespace(deps=FarmerContext(query="q", mobile=PHONE, farmer_profile_status="found"))


TECHNICIAN = {"userId": "T1", "fullName": "Kiran Patel", "mobileNumber": "9000000001"}


def test_profile_and_technicians_report_their_ages(profile_env):
    redis, _, beckn = profile_env
    fetched_at = _store(redis, fetched_hours=2, technicians=[TECHNICIAN], tech_stamp=TECH_STAMP)

    out = json.loads(asyncio.run(profile.refresh_farmer_profile(_ctx())))

    assert beckn.farmer_calls == 0
    assert out["farmer"]["fetched_at"] == fetched_at
    assert out["farmer"]["age_hours"] == 2.0
    assert out["farmer"]["refresh"] == "none running"
    assert out["farmer"]["current"] is True
    assert out["technicians"]["fetched_at"] == TECH_STAMP
    assert out["technicians"]["last_tried_at"] == TECH_STAMP
    assert out["technicians"]["age_hours"] == 0.5
    assert out["technicians"]["groups"][0]["lookup_failed"] is False
    assert out["technicians"]["groups"][0]["technicians"] == [
        {"id": "T1", "name": "Kiran Patel", "mobile_number": "9000000001"}
    ]


def test_expired_voice_profile_refreshes_and_reports_finished_just_now(profile_env):
    redis, _, beckn = profile_env
    old_stamp = (datetime.now(timezone.utc) - timedelta(hours=29)).isoformat()
    _store(redis, fetched_hours=29, technicians=[TECHNICIAN], tech_stamp=old_stamp)
    beckn.society = "NewSociety"

    async def run():
        # Voice reads the cache only, so this refresh is the tool's own: it
        # starts it, waits briefly, and answers with the refreshed record.
        out = json.loads(await profile.refresh_farmer_profile_spoken(_ctx()))
        await asyncio.gather(*fc._farmer_refreshes)
        return out

    out = asyncio.run(run())

    assert beckn.farmer_calls == 1
    assert out["farmer"]["society_name"] == "NewSociety"
    assert out["farmer"]["refresh"] == "finished just now"
    assert out["farmer"]["age_hours"] == 0.0
    assert out["farmer"]["current"] is True
    assert out["technicians"]["last_tried_at"] != old_stamp
    assert out["technicians"]["age_hours"] < 0.1
    assert out["technicians"]["groups"][0]["technicians"][0]["name"] == "Kiran Patel"


def test_a_running_refresh_is_reported_and_joined_not_repeated(profile_env):
    redis, _, beckn = profile_env
    _store(redis, fetched_hours=29, technicians=[TECHNICIAN], tech_stamp=TECH_STAMP)

    async def run():
        await redis.set(fc._refresh_lock_key(PHONE), "1", nx=True)
        out = json.loads(await profile.refresh_farmer_profile(_ctx(), refresh=True))
        started = await fc.start_farmer_refresh(PHONE)
        await redis.delete(fc._refresh_lock_key(PHONE))
        return out, started

    out, second_start = asyncio.run(run())

    assert beckn.farmer_calls == 0
    assert second_start is False
    assert out["farmer"]["refresh"].startswith("running: updating the farmer record")
    assert out["farmer"]["current"] is False
    assert out["technicians"]["retry_running"] is True


def test_failed_technician_lookup_says_when_it_was_last_tried(profile_env):
    redis, _, beckn = profile_env
    _store(redis, fetched_hours=1, technicians=None, tech_stamp=TECH_STAMP, tech_failed=True)

    out = json.loads(asyncio.run(profile.refresh_farmer_profile(_ctx())))

    assert beckn.farmer_calls == 0
    assert out["technicians"]["groups"][0]["lookup_failed"] is True
    assert out["technicians"]["last_tried_at"] == TECH_STAMP
    assert out["technicians"]["retry_running"] is False
    assert f"last tried at {TECH_STAMP}" in out["note"]
    assert "Do not say the society has no technicians" in out["note"]


def test_retry_wait_blocks_a_requested_refresh(profile_env):
    redis, _, beckn = profile_env
    _store(redis, fetched_hours=29, technicians=[TECHNICIAN], tech_stamp=TECH_STAMP)
    retry_at = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()

    async def run():
        await fc._set_refresh_attempt_state(PHONE, {"next_retry_at": retry_at})
        return json.loads(await profile.refresh_farmer_profile(_ctx(), refresh=True))

    out = asyncio.run(run())

    assert beckn.farmer_calls == 0
    assert out["farmer"]["refresh"] == "none running"
    assert out["technicians"]["next_retry_at"] == retry_at
    assert out["technicians"]["retry_running"] is False
    assert "retry" in out["note"]


def test_voice_reads_the_cache_only(profile_env, monkeypatch):
    """Voice is on a live call: its tool never does the blocking cold fetch,
    as find_animals_spoken does not."""
    redis, _, _ = profile_env
    _store(redis, fetched_hours=2, technicians=[TECHNICIAN], tech_stamp=TECH_STAMP)

    async def no_fetch(phone):
        raise AssertionError("voice must not fetch the farmer record")

    monkeypatch.setattr(profile, "get_or_fetch_farmer_data", no_fetch)

    out = json.loads(asyncio.run(profile.refresh_farmer_profile_spoken(_ctx())))

    assert out["farmer"]["age_hours"] == 2.0
    assert out["technicians"]["age_hours"] == 0.5


def test_a_failed_forced_refresh_on_a_current_record_reports_not_updated(profile_env, monkeypatch):
    """Strict review B1: forcing a refresh on a one-hour-old record whose
    upstream fetch errors fast must not read as "finished just now" with
    current true. The cache keeps the old envelope and stamps the failure
    only in its attempt state, so unchanged fetchedAt is the signal."""
    redis, _, beckn = profile_env
    stored_at = _store(redis, fetched_hours=1, technicians=[TECHNICIAN], tech_stamp=TECH_STAMP)

    async def farmer_error(phone):
        beckn.farmer_calls += 1
        return None, FarmerFetchOutcome.ERROR

    monkeypatch.setattr(fc, "fetch_farmer_info_with_outcome", farmer_error)

    async def run():
        out = json.loads(await profile.refresh_farmer_profile(_ctx(), refresh=True))
        await asyncio.gather(*fc._farmer_refreshes)
        return out

    out = asyncio.run(run())

    assert beckn.farmer_calls == 1
    assert out["farmer"]["fetched_at"] == stored_at
    assert out["farmer"]["refresh"] == "finished, but the farmer record was not updated"
    assert out["farmer"]["current"] is False
    assert out["technicians"]["next_retry_at"] is not None


def test_prepare_hides_the_tool_without_a_resolved_farmer():
    tool_def = SimpleNamespace(name="refresh_farmer_profile")

    found = SimpleNamespace(deps=FarmerContext(query="q", mobile=PHONE, farmer_profile_status="found"))
    anonymous = SimpleNamespace(deps=FarmerContext(query="q", farmer_profile_status="anonymous"))

    assert asyncio.run(profile.prepare_refresh_farmer_profile(found, tool_def)) is tool_def
    assert asyncio.run(profile.prepare_refresh_farmer_profile(anonymous, tool_def)) is None


def test_no_mobile_reports_unavailable():
    ctx = SimpleNamespace(deps=FarmerContext(query="q", farmer_profile_status="anonymous"))

    out = asyncio.run(profile.refresh_farmer_profile(ctx))

    assert "not available" in out
