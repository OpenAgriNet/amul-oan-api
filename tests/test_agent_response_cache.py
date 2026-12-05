import pytest

from agents.tools import response_cache


class MemoryCache:
    def __init__(self):
        self.values = {}
        self.get_calls = []
        self.set_calls = []
        self.delete_calls = []

        self.multi_get_calls = []

    async def get(self, key, *, namespace):
        self.get_calls.append((key, namespace))
        return self.values.get((namespace, key))

    async def multi_get(self, keys, *, namespace):
        self.multi_get_calls.append((list(keys), namespace))
        return [self.values.get((namespace, key)) for key in keys]

    async def set(self, key, value, *, ttl, namespace):
        self.set_calls.append((key, value, ttl, namespace))
        self.values[(namespace, key)] = value

    async def delete(self, key, *, namespace):
        self.delete_calls.append((key, namespace))
        self.values.pop((namespace, key), None)


def _policy():
    return response_cache.ResponseCachePolicy(
        name="test-profile",
        ttl_seconds=30,
        negative_ttl_seconds=7,
    )


@pytest.mark.asyncio
async def test_successful_response_is_cached_with_hashed_identity(monkeypatch):
    memory = MemoryCache()
    monkeypatch.setattr(response_cache, "cache", memory)
    loads = 0

    async def loader():
        nonlocal loads
        loads += 1
        return {"name": "farmer"}

    arguments = dict(
        policy=_policy(),
        identity={"mobile": "9000000000"},
        loader=loader,
        encode=lambda value: value,
        decode=lambda value: value,
        is_negative=lambda value: not value,
    )
    first = await response_cache.get_or_load(**arguments)
    second = await response_cache.get_or_load(**arguments)

    assert first == second == {"name": "farmer"}
    assert loads == 1
    assert memory.set_calls[0][2] == 30
    assert "9000000000" not in memory.set_calls[0][0]


@pytest.mark.asyncio
async def test_timed_load_reports_when_the_response_was_fetched(monkeypatch):
    """Issue 598: chat's farmer context is built from these caches, so a timed
    load must say when the cached response was fetched, on a miss and on a hit."""
    from datetime import datetime, timezone

    memory = MemoryCache()
    monkeypatch.setattr(response_cache, "cache", memory)
    loads = 0

    async def loader():
        nonlocal loads
        loads += 1
        return ["fresh"]

    arguments = dict(
        policy=_policy(),
        identity={"mobile": "9000000000"},
        loader=loader,
        encode=lambda value: value,
        decode=lambda value: value,
        is_negative=lambda value: not value,
    )
    value, fetched_at = await response_cache.get_or_load_timed(**arguments)
    again, cached_at = await response_cache.get_or_load_timed(**arguments)

    assert (value, again) == (["fresh"], ["fresh"])
    assert loads == 1
    assert cached_at == fetched_at
    stamped = datetime.fromisoformat(fetched_at)
    assert abs((datetime.now(timezone.utc) - stamped).total_seconds()) < 60


@pytest.mark.asyncio
async def test_timed_load_of_a_legacy_entry_without_a_stamp_reports_none(monkeypatch):
    memory = MemoryCache()
    monkeypatch.setattr(response_cache, "cache", memory)
    key = response_cache._cache_key(_policy(), {"id": "private"})
    memory.values[(response_cache._CACHE_NAMESPACE, key)] = {
        "version": response_cache._CACHE_VERSION,
        "value": ["cached"],
    }

    async def loader():
        raise AssertionError("cache hit expected")

    value, fetched_at = await response_cache.get_or_load_timed(
        policy=_policy(),
        identity={"id": "private"},
        loader=loader,
        encode=lambda value: value,
        decode=lambda value: value,
        is_negative=lambda value: not value,
    )

    assert value == ["cached"]
    assert fetched_at is None


@pytest.mark.asyncio
async def test_negative_response_uses_short_ttl_and_force_refresh_replaces_it(monkeypatch):
    memory = MemoryCache()
    monkeypatch.setattr(response_cache, "cache", memory)
    values = [[], ["fresh"]]

    async def loader():
        return values.pop(0)

    arguments = dict(
        policy=_policy(),
        identity={"tag": "TAG-1"},
        loader=loader,
        encode=lambda value: value,
        decode=lambda value: value,
        is_negative=lambda value: not value,
    )
    assert await response_cache.get_or_load(**arguments) == []
    assert memory.set_calls[-1][2] == 7
    assert await response_cache.get_or_load(**arguments, force_refresh=True) == ["fresh"]
    assert memory.set_calls[-1][2] == 30
    assert len(memory.get_calls) == 1


@pytest.mark.asyncio
async def test_loader_failure_is_never_cached(monkeypatch):
    memory = MemoryCache()
    monkeypatch.setattr(response_cache, "cache", memory)

    async def loader():
        raise RuntimeError("provider failed")

    with pytest.raises(RuntimeError, match="provider failed"):
        await response_cache.get_or_load(
            policy=_policy(),
            identity={"id": "private"},
            loader=loader,
            encode=lambda value: value,
            decode=lambda value: value,
            is_negative=lambda value: False,
        )

    assert memory.set_calls == []


@pytest.mark.asyncio
async def test_invalid_cached_value_is_discarded_and_reloaded(monkeypatch):
    memory = MemoryCache()
    monkeypatch.setattr(response_cache, "cache", memory)
    key = response_cache._cache_key(_policy(), {"id": "private"})
    memory.values[(response_cache._CACHE_NAMESPACE, key)] = {
        "version": response_cache._CACHE_VERSION,
        "value": "invalid",
    }

    async def loader():
        return ["live"]

    def decode(item):
        if not isinstance(item, list):
            raise ValueError("not a list")
        return item

    value = await response_cache.get_or_load(
        policy=_policy(),
        identity={"id": "private"},
        loader=loader,
        encode=lambda item: item,
        decode=decode,
        is_negative=lambda item: not item,
    )

    assert value == ["live"]
    assert memory.delete_calls == [(key, response_cache._CACHE_NAMESPACE)]


@pytest.mark.asyncio
async def test_cache_outage_fails_open(monkeypatch):
    class UnavailableCache:
        async def get(self, *args, **kwargs):
            raise ConnectionError("redis unavailable")

        async def set(self, *args, **kwargs):
            raise ConnectionError("redis unavailable")

    monkeypatch.setattr(response_cache, "cache", UnavailableCache())

    async def loader():
        return ["live"]

    value = await response_cache.get_or_load(
        policy=_policy(),
        identity={"id": "private"},
        loader=loader,
        encode=lambda item: item,
        decode=lambda item: item,
        is_negative=lambda item: not item,
    )

    assert value == ["live"]


def test_banas_visit_ttl_follows_the_animal_ttl_unless_set(monkeypatch):
    from app.config import Settings

    monkeypatch.setenv("AGENT_ANIMAL_CACHE_TTL_SECONDS", "21600")
    monkeypatch.delenv("AGENT_BANAS_CACHE_TTL_SECONDS", raising=False)
    assert Settings().agent_banas_cache_ttl_seconds == 21600
    monkeypatch.setenv("AGENT_BANAS_CACHE_TTL_SECONDS", "120")
    assert Settings().agent_banas_cache_ttl_seconds == 120


@pytest.mark.asyncio
async def test_prefetched_block_reads_every_entry_in_one_mget(monkeypatch):
    memory = MemoryCache()
    monkeypatch.setattr(response_cache, "cache", memory)
    policy = _policy()
    loads = []

    def arguments(item):
        async def loader():
            loads.append(item)
            return [item]

        return dict(
            policy=policy, identity={"tag": item}, loader=loader,
            encode=lambda value: value, decode=lambda value: value, is_negative=lambda value: not value,
        )

    await response_cache.get_or_load(**arguments("cached"))
    memory.get_calls.clear()

    async with response_cache.prefetched([(policy, {"tag": "cached"}), (policy, {"tag": "missing"})]):
        hit = await response_cache.get_or_load(**arguments("cached"))
        miss = await response_cache.get_or_load(**arguments("missing"))

    assert (hit, miss) == (["cached"], ["missing"])
    assert len(memory.multi_get_calls) == 1 and memory.get_calls == []
    assert loads == ["cached", "missing"]  # the warm-up load, then the miss
    await response_cache.get_or_load(**arguments("cached"))
    assert len(memory.get_calls) == 1  # outside the block, a normal GET again


@pytest.mark.asyncio
async def test_farmer_context_reads_a_whole_herd_from_the_cache_in_one_round_trip(monkeypatch):
    from agents import farmer_context
    from agents.tools.beckn import amul
    from agents.tools.models.animal import AnimalModel
    from agents.tools.models.cvcc import CvccHealthResponseModel
    from agents.tools.models.farmer import FarmerModel

    memory = MemoryCache()
    monkeypatch.setattr(response_cache, "cache", memory)
    tags = [f"TAG-{n}" for n in range(59)]
    for tag in tags:
        for policy, identity in amul.animal_cache_entries(tag, "U-KAIRA", cvcc=True):
            model = (
                AnimalModel.model_validate({"tagNumber": tag, "breed": "Gir"})
                if policy is response_cache.ANIMAL_CACHE_POLICY
                else CvccHealthResponseModel.model_validate({"msg": "success", "data": {"Tag": tag}})
            )
            key = response_cache._cache_key(policy, identity)
            memory.values[(response_cache._CACHE_NAMESPACE, key)] = {
                "version": response_cache._CACHE_VERSION, "value": amul._dump_optional_model(model),
            }

    async def farmers(mobile, **kwargs):
        return [FarmerModel.model_validate({
            "unionName": "Kaira", "unionCode": "U-KAIRA", "societyCode": "S1",
            "farmerCode": "F1", "farmerName": "Farmer One", "tagNo": ",".join(tags),
        })], None

    async def technicians(**kwargs):
        return [], None

    async def no_live_call(*args, **kwargs):
        raise AssertionError("cache hit expected")

    monkeypatch.setattr(farmer_context, "fetch_authenticated_farmers_timed", farmers)
    monkeypatch.setattr(farmer_context, "search_ai_technicians_timed", technicians)
    monkeypatch.setattr(amul, "_fetch_animal_profile_live", no_live_call)
    monkeypatch.setattr(amul, "_fetch_cvcc_health_live", no_live_call)

    bundle = await farmer_context.get_farmer_context_bundle_by_mobile("9000000000")

    assert all(tag in bundle.markdown for tag in tags)
    assert len(memory.multi_get_calls) == 1 and len(memory.multi_get_calls[0][0]) == 2 * len(tags)
    assert memory.get_calls == []



@pytest.mark.asyncio
async def test_banas_herd_reads_once_and_still_caps_visits(monkeypatch):
    from agents import farmer_context
    from agents.tools.beckn import amul
    from agents.tools.models.animal import AnimalModel
    from agents.tools.models.banas_visit import BanasOperatedVisitModel
    from agents.tools.models.farmer import FarmerModel

    memory = MemoryCache()
    monkeypatch.setattr(response_cache, "cache", memory)
    tags = [f"TAG{n:02d}" for n in range(20)]
    for tag in tags:
        animal_entry, visits_entry = amul.animal_cache_entries(tag, "U-BANAS", banas=True)
        visits = [BanasOperatedVisitModel.model_validate({
            "VisitCode": f"V{tag}-{d}", "VisitNoteDate": f"{d:02d}.{1 + int(tag[3:]) % 12:02d}.2026 10:00",
        }) for d in range(1, 6)]
        for (policy, identity), value in (
            (animal_entry, amul._dump_optional_model(AnimalModel.model_validate({"tagNumber": tag}))),
            (visits_entry, amul._dump_model_list(visits)),
        ):
            key = response_cache._cache_key(policy, identity)
            memory.values[(response_cache._CACHE_NAMESPACE, key)] = {"version": response_cache._CACHE_VERSION, "value": value}

    async def farmers(mobile, **kwargs):
        return [FarmerModel.model_validate({
            "unionName": "Banas", "unionCode": "U-BANAS", "societyCode": "S1", "farmerCode": "F1", "tagNo": tags,
        })], None

    async def technicians(**kwargs):
        return [], None

    async def no_live_call(*args, **kwargs):
        raise AssertionError("cache hit expected")

    monkeypatch.setattr(farmer_context, "fetch_authenticated_farmers_timed", farmers)
    monkeypatch.setattr(farmer_context, "search_ai_technicians_timed", technicians)
    monkeypatch.setattr(amul, "_fetch_animal_profile_live", no_live_call)
    monkeypatch.setattr(amul, "_fetch_banas_visits_live", no_live_call)

    markdown = (await farmer_context.get_farmer_context_bundle_by_mobile("9000000000")).markdown

    assert len(memory.multi_get_calls) == 1 and len(memory.multi_get_calls[0][0]) == 40
    assert memory.get_calls == []
    assert markdown.count("##### Visit ") == 40
    assert "only the 40 most recent of 100 are listed" in markdown
    for tag in tags:
        section = markdown.split(f"### Animal {tag}")[1].split("### Animal")[0]
        assert "- **Older operated visits not shown:**" in section
