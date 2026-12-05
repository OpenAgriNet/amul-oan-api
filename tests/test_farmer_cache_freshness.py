"""Farmer profile and technician freshness in the shared cache (issue 598).

find_animals says how old the animal records are from ``animalsFetchedAt``.
The farmer record itself carries ``fetchedAt`` and, from this change, the
technician list carries the time its lookup last ran, so both surfaces can
say the same thing about the profile and the technicians instead of only
"fresh/stale".
"""
import asyncio
import copy
from datetime import datetime, timedelta, timezone

import pytest

import agents.tools.farmer_cache as fc
from agents.tools.beckn.amul import AITechnicianRecord
from agents.tools.farmer import FarmerFetchOutcome
from agents.tools.models.farmer_transport import FarmerDataEnvelope, FarmerRecord
from app.config import settings
from app.core.cache import build_cache_key

PHONE = "9876543210"
NOW = datetime.now(timezone.utc)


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


@pytest.fixture
def cache_env(monkeypatch):
    redis = _Redis()
    cache = _Cache(redis)
    monkeypatch.setattr(fc, "redis_client", redis)
    monkeypatch.setattr(fc, "cache", cache)
    monkeypatch.setattr(settings, "voice_route_enabled", False)
    return redis, cache


def _envelope(**values):
    values.setdefault("lookupStatus", "found")
    return FarmerDataEnvelope(**values)


def test_profile_and_technician_ages_come_from_their_own_fetch_times():
    envelope = _envelope(
        fetchedAt=(NOW - timedelta(hours=2)).isoformat(),
        aiTechniciansFetchedAt=(NOW - timedelta(minutes=30)).isoformat(),
    )

    assert 7100 < fc.profile_age_seconds(envelope) < 7300
    assert 1700 < fc.technicians_age_seconds(envelope) < 1900


def test_ages_are_none_when_never_fetched_or_unreadable():
    assert fc.profile_age_seconds(None) is None
    assert fc.technicians_age_seconds(None) is None
    assert fc.profile_age_seconds(_envelope()) is None
    assert fc.technicians_age_seconds(_envelope(fetchedAt=NOW.isoformat())) is None
    assert fc.profile_age_seconds(_envelope(fetchedAt="not a time")) is None
    assert fc.technicians_age_seconds(_envelope(aiTechniciansFetchedAt="not a time")) is None


def test_profile_expired_uses_the_found_and_negative_intervals():
    found_old = _envelope(
        fetchedAt=(NOW - timedelta(seconds=fc.FARMER_REFRESH_INTERVAL + 60)).isoformat()
    )
    found_new = _envelope(fetchedAt=(NOW - timedelta(hours=1)).isoformat())
    missing_old = _envelope(
        lookupStatus="not_found",
        fetchedAt=(NOW - timedelta(seconds=fc.FARMER_NEGATIVE_REFRESH_INTERVAL + 60)).isoformat(),
    )

    assert fc.profile_expired(found_old) is True
    assert fc.profile_expired(found_new) is False
    assert fc.profile_expired(missing_old) is True
    assert fc.profile_expired(_envelope()) is True


def _stub_refresh(monkeypatch, technicians):
    async def farmer(phone):
        record = FarmerRecord.model_validate({
            "farmerName": "Ramesh", "farmerCode": "F1", "societyName": "Anand",
            "societyCode": "S1", "unionCode": "U1", "tagNo": "102030401111",
        })
        return [record], FarmerFetchOutcome.FOUND

    monkeypatch.setattr(fc, "fetch_farmer_info_with_outcome", farmer)
    monkeypatch.setattr(fc, "search_ai_technicians", technicians)


def test_refresh_stamps_the_technician_fetch_time_on_success(cache_env, monkeypatch):
    async def technicians(**kwargs):
        return [AITechnicianRecord(userId="T1", fullName="Kiran", mobileNumber="9000000001")]

    _stub_refresh(monkeypatch, technicians)
    envelope = asyncio.run(fc.refresh_farmer_data(PHONE))

    assert envelope.aiTechnicians[0]["techniciansLookupFailed"] is False
    stamped = datetime.fromisoformat(envelope.aiTechniciansFetchedAt)
    assert abs((datetime.now(timezone.utc) - stamped).total_seconds()) < 60


def test_refresh_stamps_the_technician_fetch_time_when_the_lookup_fails(cache_env, monkeypatch):
    """A failed lookup still records when it was last tried: the agent must be
    able to say when, not only that technicians are unavailable."""
    async def technicians(**kwargs):
        raise RuntimeError("upstream down")

    _stub_refresh(monkeypatch, technicians)
    envelope = asyncio.run(fc.refresh_farmer_data(PHONE))

    assert envelope.aiTechnicians[0]["techniciansLookupFailed"] is True
    stamped = datetime.fromisoformat(envelope.aiTechniciansFetchedAt)
    assert abs((datetime.now(timezone.utc) - stamped).total_seconds()) < 60


def test_retry_at_is_reported_only_while_the_wait_is_active(cache_env):
    future = (NOW + timedelta(minutes=10)).isoformat()
    past = (NOW - timedelta(minutes=10)).isoformat()

    asyncio.run(fc._set_refresh_attempt_state(PHONE, {"next_retry_at": future}))
    assert asyncio.run(fc.farmer_refresh_retry_at(PHONE)) == future

    asyncio.run(fc._set_refresh_attempt_state(PHONE, {"next_retry_at": past}))
    assert asyncio.run(fc.farmer_refresh_retry_at(PHONE)) is None

    asyncio.run(fc._clear_refresh_attempt_state(PHONE))
    assert asyncio.run(fc.farmer_refresh_retry_at(PHONE)) is None
