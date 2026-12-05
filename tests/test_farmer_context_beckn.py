import pytest

from agents import farmer_context
from agents.tools.models.animal import AnimalModel
from agents.tools.models.farmer import FarmerModel


def _farmer(**values) -> FarmerModel:
    return FarmerModel.model_validate(values)


def test_structured_location_uses_one_complete_record():
    assert farmer_context._collect_farmer_location([
        _farmer(village="Bagodara", district="Ahmedabad", state="Gujarat")
    ]) == {
        "village": "bagodara",
        "district": "ahmedabad",
        "state": "gujarat",
    }


def test_structured_location_is_withheld_when_districts_disagree():
    assert farmer_context._collect_farmer_location([
        _farmer(village="Bagodara", district="Ahmedabad"),
        _farmer(village="Vijapur", district="Mehsana"),
    ]) == {}


def test_structured_location_keeps_district_but_withholds_ambiguous_village():
    assert farmer_context._collect_farmer_location([
        _farmer(village="Bagodara", district="Ahmedabad"),
        _farmer(village="Kerala", district="Ahmedabad"),
    ]) == {"district": "ahmedabad"}


def test_structured_location_never_combines_separate_partial_records():
    assert farmer_context._collect_farmer_location([
        _farmer(village="Bagodara"),
        _farmer(district="Mehsana"),
    ]) == {"district": "mehsana"}


@pytest.mark.asyncio
async def test_chat_context_uses_directed_beckn_farmer_animal_and_banas_callbacks(monkeypatch):
    calls = []

    async def farmers(mobile, **kwargs):
        calls.append(("farmer", mobile))
        return [FarmerModel.model_validate({
            "unionName": "Banas",
            "unionCode": "U-BANAS",
            "societyCode": "S1",
            "farmerCode": "F1",
            "farmerName": "Farmer One",
            "tagNo": "TAG-OWNED",
        })], None

    async def animal(tag, **kwargs):
        calls.append(("animal", tag, kwargs["union_code"]))
        return AnimalModel.model_validate({"tagNumber": tag, "breed": "Gir"})

    async def visits(tag, **kwargs):
        calls.append(("banas", tag, kwargs["union_code"]))
        return []

    async def technicians(**kwargs):
        calls.append(("ait", kwargs["union_code"], kwargs["society_code"]))
        return [], None

    monkeypatch.setattr(farmer_context, "fetch_authenticated_farmers_timed", farmers)
    monkeypatch.setattr(farmer_context, "fetch_animal_profile", animal)
    monkeypatch.setattr(farmer_context, "fetch_banas_visits", visits)
    monkeypatch.setattr(farmer_context, "search_ai_technicians_timed", technicians)

    bundle = await farmer_context.get_farmer_context_bundle_by_mobile("9000000000")
    markdown, unions, _location = bundle.markdown, bundle.unions, bundle.location

    assert unions == ["banas"]
    assert "TAG-OWNED" in markdown
    assert "gir" in markdown
    assert calls == [
        ("farmer", "9000000000"),
        ("ait", "U-BANAS", "S1"),
        ("animal", "TAG-OWNED", "U-BANAS"),
        ("banas", "TAG-OWNED", "U-BANAS"),
    ]


PROFILE_STAMP = "2026-12-05T07:00:00+00:00"
TECHNICIAN_STAMP = "2026-12-05T09:30:00+00:00"


@pytest.mark.asyncio
async def test_chat_context_says_when_profile_and_technicians_were_fetched(monkeypatch):
    """Issue 598: the chat context comes from the Beckn response caches and
    never said how old it was. It now carries both fetch times."""
    async def farmers(mobile, **kwargs):
        return [FarmerModel.model_validate({
            "unionName": "Banas", "unionCode": "U-BANAS", "societyCode": "S1",
            "farmerCode": "F1", "farmerName": "Farmer One", "tagNo": "TAG-OWNED",
        })], PROFILE_STAMP

    async def technicians(**kwargs):
        return [], TECHNICIAN_STAMP

    monkeypatch.setattr(farmer_context, "fetch_authenticated_farmers_timed", farmers)
    monkeypatch.setattr(farmer_context, "search_ai_technicians_timed", technicians)

    bundle = await farmer_context.get_farmer_context_bundle_by_mobile("9000000000")

    assert f"Farmer profile fetched at:** {PROFILE_STAMP}" in bundle.markdown
    assert f"AI technician list fetched at:** {TECHNICIAN_STAMP}" in bundle.markdown


@pytest.mark.asyncio
async def test_chat_context_failed_technician_lookup_says_when_it_was_last_tried(monkeypatch):
    async def farmers(mobile, **kwargs):
        return [FarmerModel.model_validate({
            "unionName": "Banas", "unionCode": "U-BANAS", "societyCode": "S1",
            "farmerCode": "F1", "farmerName": "Farmer One",
        })], PROFILE_STAMP

    async def technicians(**kwargs):
        raise RuntimeError("upstream down")

    monkeypatch.setattr(farmer_context, "fetch_authenticated_farmers_timed", farmers)
    monkeypatch.setattr(farmer_context, "search_ai_technicians_timed", technicians)

    bundle = await farmer_context.get_farmer_context_bundle_by_mobile("9000000000")

    assert "AI technician details could not be fetched right now" in bundle.markdown
    assert "AI technician lookup last tried at:**" in bundle.markdown
    assert "Do not say the society has no technicians" in bundle.markdown


@pytest.mark.asyncio
async def test_chat_context_reports_explicit_farmer_not_found(monkeypatch):
    async def farmers(_mobile, **_kwargs):
        return [], None

    monkeypatch.setattr(farmer_context, "fetch_authenticated_farmers_timed", farmers)

    bundle = await farmer_context.get_farmer_context_bundle_by_mobile("9000000000")
    markdown, unions, location = bundle.markdown, bundle.unions, bundle.location

    assert "No farmer information found" in markdown
    assert unions == []
    assert location == {}


@pytest.mark.asyncio
async def test_chat_context_preserves_farmer_and_animal_when_visit_lookup_fails(monkeypatch):
    async def farmers(mobile, **kwargs):
        return [FarmerModel.model_validate({
            "unionName": "Banas",
            "unionCode": "U-BANAS",
            "societyCode": "S1",
            "farmerCode": "F1",
            "farmerName": "Farmer One",
            "district": "Banaskantha",
            "tagNo": "TAG-OWNED",
        })], None

    async def animal(tag, **kwargs):
        return AnimalModel.model_validate({"tagNumber": tag, "breed": "Gir"})

    async def visits(tag, **kwargs):
        raise RuntimeError("visit provider unavailable")

    async def technicians(**kwargs):
        return [], None

    monkeypatch.setattr(farmer_context, "fetch_authenticated_farmers_timed", farmers)
    monkeypatch.setattr(farmer_context, "fetch_animal_profile", animal)
    monkeypatch.setattr(farmer_context, "fetch_banas_visits", visits)
    monkeypatch.setattr(farmer_context, "search_ai_technicians_timed", technicians)

    bundle = await farmer_context.get_farmer_context_bundle_by_mobile("9000000000")
    markdown, unions, location = bundle.markdown, bundle.unions, bundle.location

    assert "farmer one" in markdown
    assert "gir" in markdown
    assert unions == ["banas"]
    assert location["district"] == "banaskantha"


@pytest.mark.asyncio
async def test_operated_visits_are_capped_newest_first(monkeypatch):
    """amul-oan-api#651: every visit of every animal went into the prompt and
    overflowed Gemma's context. Keep the newest 3 per animal, 40 in all."""
    from agents.tools.models.banas_visit import BanasOperatedVisitModel

    tags = [f"TAG{i:02d}" for i in range(20)]

    async def farmers(mobile, **kwargs):
        return [FarmerModel.model_validate({
            "unionName": "Banas", "unionCode": "U1", "societyCode": f"S{r}",
            "farmerCode": f"F{r}", "tagNo": tags[r * 10:(r + 1) * 10],
        }) for r in range(2)], None

    async def animal(tag, **kwargs):
        return AnimalModel.model_validate({"tagNumber": tag})

    async def visits(tag, **kwargs):
        # Source order is not trusted: oldest first here. Day d is visit V<tag>-d.
        return [BanasOperatedVisitModel.model_validate({
            "VisitCode": f"V{tag}-{d:02d}",
            "VisitNoteDate": f"{d:02d}.{1 + int(tag[3:]) % 12:02d}.2026 10:00",
        }) for d in range(1, 11)]

    async def technicians(**kwargs):
        return [], None

    monkeypatch.setattr(farmer_context, "fetch_authenticated_farmers_timed", farmers)
    monkeypatch.setattr(farmer_context, "fetch_animal_profile", animal)
    monkeypatch.setattr(farmer_context, "fetch_banas_visits", visits)
    monkeypatch.setattr(farmer_context, "search_ai_technicians_timed", technicians)

    markdown = (await farmer_context.get_farmer_context_bundle_by_mobile("9000000000")).markdown

    assert markdown.count("##### Visit ") == 40
    header = markdown.split("## Farmer 1")[0]
    assert "only the 40 most recent of 200 are listed" in header
    assert 'An animal with an "Older operated visits not shown" line' in header
    # TAG11 has the latest month (December): its newest three, newest first.
    section = markdown.split("### Animal TAG11")[1].split("### Animal")[0]
    assert "- **Older operated visits not shown:** 7" in section
    assert [line.split()[-1] for line in section.splitlines() if "Visit code" in line] == [
        "VTAG11-10", "VTAG11-09", "VTAG11-08",
    ]
    # TAG00 (January) is among the oldest: all its visits fall outside the 40.
    section = markdown.split("### Animal TAG00")[1].split("### Animal")[0]
    assert "- **Older operated visits not shown:** 10" in section
    assert "Visit code" not in section
