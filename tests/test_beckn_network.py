"""Tests for the Beckn network client (agents/tools/beckn/network.py).

Mocks the HTTP layer so no live services are needed; asserts the Beckn
on_search / on_confirm payloads are formatted into the same string contract the
direct tools return, and that errors (NACK) are surfaced cleanly.
"""
import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load beckn_network directly by path so we don't trigger agents/tools/__init__
# (which imports pydantic_ai + every heavy tool). The module itself only needs
# httpx, app.config, and helpers.utils.
_spec = importlib.util.spec_from_file_location(
    "beckn_network", ROOT / "agents" / "tools" / "beckn" / "network.py"
)
bn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bn)


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeAsyncClient:
    """Stands in for httpx.AsyncClient; returns a queued payload per POST."""
    def __init__(self, payload):
        self._payload = payload
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, url, json=None):
        self.calls.append((url, json))
        return _FakeResponse(self._payload)


def _leg_result(leg, items):
    return {"message": {"catalog": {"providers": [{"id": leg, "items": items}]}}}


def _seeker_payload(leg, items):
    return {"results": {leg: _leg_result(leg, items)}}


VET_ITEMS = [
    {"id": "doc-1#3", "descriptor": {"name": "Mastitis care", "long_desc": "Treat with intramammary antibiotics after stripping."},
     "tags": [{"code": "source", "value": "Merck Vet Manual"}, {"code": "score", "value": "0.91"}]},
]
SCHEME_ITEMS = [
    {"id": "banas-cattle-insurance", "descriptor": {"name": "Cattle Insurance", "long_desc": "Cover for milch cattle."},
     "tags": [{"code": "union", "value": "banas"}, {"code": "category", "value": "insurance"}]},
    {"id": "kutch-mineral", "descriptor": {"name": "Mineral Mixture", "long_desc": "Free mineral mixture."},
     "tags": [{"code": "union", "value": "kutch"}, {"code": "category", "value": "input-support"}]},
]
# Bharat Vistaar central schemes, served by the configured Vistaar leg. The `id` is
# the scheme CODE, which is the ONLY thing that leg matches on.
VISTAAR_SCHEME_ITEMS = [
    {"id": "kcc", "descriptor": {"name": "Kisan Credit Card", "long_desc": "Short-term credit for farmers."},
     "tags": [{"code": "category", "value": "credit"}, {"code": "source", "value": "Bharat Vistaar"}]},
    {"id": "pmfby", "descriptor": {"name": "Pradhan Mantri Fasal Bima Yojana", "long_desc": "Crop insurance cover."},
     "tags": [{"code": "category", "value": "insurance"}, {"code": "source", "value": "Bharat Vistaar"}]},
]


class _RealisticSeekerClient(_FakeAsyncClient):
    """A seeker mock that models the legs' REAL, DISJOINT query vocabularies.

    This is the whole point of these tests. The previous mock answered every
    requested leg with its full item list whatever the query, so a fan-out that
    sent one shared string to both legs looked perfectly healthy — which is
    exactly how a tool that returned zero `bharat-vistaar` records on every live
    call shipped green. Measured on dev (12/12 reps):

        query "schemes" -> moa 0, amulschemes 15
        query "kcc"     -> moa 1, amulschemes 0

    So, faithfully:
      * `amulschemes` does loose free-text matching over scheme TITLES, and
        treats "schemes" / an empty query as "list the catalogue".
      * `moa` matches the exact scheme CODE and nothing else — no title, no
        synonym, no substring.

    A mock more permissive than the service proves nothing; this one is not.
    """

    def __init__(self, union_items=None, vistaar_items=None, errors=None, dead_legs=()):
        super().__init__(None)
        self._union = SCHEME_ITEMS if union_items is None else union_items
        self._vistaar = VISTAAR_SCHEME_ITEMS if vistaar_items is None else vistaar_items
        self._errors = errors or {}
        self._dead = set(dead_legs)

    def _match(self, leg, query):
        q = (query or "").strip().lower()
        if leg == bn.SCHEMES_LEG:
            if q in ("", "schemes"):
                return list(self._union)
            tokens = [t for t in q.split() if len(t) >= 3]
            return [
                it for it in self._union
                if any(t in it["descriptor"]["name"].lower() for t in tokens)
            ]
        if leg == bn.VISTAAR_LEG:
            # Exact code only. "schemes", "Kisan Credit Card", "crop insurance"
            # all return an empty catalogue here, as they do live.
            return [it for it in self._vistaar if it["id"] == q]
        return []

    async def post(self, url, json=None):
        self.calls.append((url, json))
        asked = (json or {}).get("legs") or []
        query = (json or {}).get("query", "")
        results, errors = {}, {}
        for leg in asked:
            if leg in self._dead:
                results[leg] = None
                if leg in self._errors:
                    errors[leg] = self._errors[leg]
            else:
                results[leg] = _leg_result(leg, self._match(leg, query))
        body = {"elapsed_ms": 5, "results": results}
        if errors:
            body["errors"] = errors
        return _FakeResponse(body)


def _queries_by_leg(calls):
    """{leg: query} actually sent, asserting one leg per request."""
    out = {}
    for _url, body in calls:
        legs = body["legs"]
        assert len(legs) == 1, f"expected one leg per request, got {legs}"
        out[legs[0]] = body["query"]
    return out


@pytest.mark.asyncio
async def test_vet_search_formats_items_with_source():
    fake = _FakeAsyncClient(_seeker_payload("amulvet", VET_ITEMS))
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_search_documents("mastitis", top_k=5)
    assert "Mastitis care" in out
    assert "intramammary antibiotics" in out
    assert "source: Merck Vet Manual" in out
    # scoped to the vet leg only
    assert fake.calls[0][1]["legs"] == ["amulvet"]


@pytest.mark.asyncio
async def test_vet_search_clamps_top_k_to_supported_range():
    items = [
        {
            "id": f"doc-{index}",
            "descriptor": {"name": f"Document {index}", "long_desc": "Text"},
        }
        for index in range(25)
    ]
    fake = _FakeAsyncClient(_seeker_payload("amulvet", items))
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        minimum = await bn.network_search_documents("mastitis", top_k=0)
    assert "1. Document 0" in minimum
    assert "2. Document 1" not in minimum

    fake = _FakeAsyncClient(_seeker_payload("amulvet", items))
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        maximum = await bn.network_search_documents("mastitis", top_k=999)
    assert "20. Document 19" in maximum
    assert "21. Document 20" not in maximum


@pytest.mark.asyncio
async def test_vet_search_reads_core_tag_groups():
    items = [
        {
            **VET_ITEMS[0],
            "tags": [
                {
                    "descriptor": {"code": "attributes"},
                    "list": [
                        {
                            "descriptor": {"code": "source"},
                            "value": "Canonical source",
                        }
                    ],
                }
            ],
        }
    ]
    fake = _FakeAsyncClient(_seeker_payload("amulvet", items))
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_search_documents("mastitis")
    assert "source: Canonical source" in out


@pytest.mark.asyncio
async def test_vet_search_empty():
    fake = _FakeAsyncClient(_seeker_payload("amulvet", []))
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_search_documents("nonsense")
    assert "No relevant documents" in out


@pytest.mark.asyncio
async def test_vet_search_dead_leg_is_not_reported_as_no_documents():
    """Same failure/empty distinction as scheme discovery: a leg the seeker
    reports as failed must not read as an empty knowledge base."""
    fake = _FakeAsyncClient({"results": {"amulvet": None}, "errors": {"amulvet": "timeout"}})
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_search_documents("mastitis")
    assert "temporarily unavailable" in out.lower()
    assert "No relevant documents" not in out


@pytest.mark.asyncio
async def test_union_schemes_filters_by_union():
    fake = _FakeAsyncClient(_seeker_payload("amulschemes", SCHEME_ITEMS))
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_union_schemes("insurance", union="banas")
    parsed = json.loads(out)
    assert all(s["union"] == "banas" for s in parsed)
    assert parsed[0]["scheme_title"] == "Cattle Insurance"
    intent = fake.calls[0][1]["intent"]
    assert intent["provider"]["id"] == "banas-union"
    assert intent["tags"][0]["descriptor"]["code"] == "filter"
    assert intent["tags"][0]["list"][0] == {
        "descriptor": {"code": "union"},
        "value": "banas",
    }


@pytest.mark.asyncio
async def test_union_provider_mismatch_does_not_fall_back_to_other_union():
    fake = _FakeAsyncClient(_seeker_payload("amulschemes", [SCHEME_ITEMS[1]]))
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_union_schemes("mineral", union="banas")
    assert "No scheme data was found" in out


@pytest.mark.asyncio
async def test_mock_reproduces_the_disjoint_leg_vocabularies():
    """Guards the guard. If this ever passes with a permissive mock, every test
    below is vacuous, so pin the measured dev behaviour explicitly: one shared
    query string CANNOT satisfy both legs."""
    fake = _RealisticSeekerClient()
    # "schemes" — the string the old code sent — is empty on the central leg.
    assert fake._match(bn.SCHEMES_LEG, "schemes") == SCHEME_ITEMS
    assert fake._match(bn.VISTAAR_LEG, "schemes") == []
    # ...and a code is empty on the union leg.
    assert fake._match(bn.VISTAAR_LEG, "kcc") == [VISTAAR_SCHEME_ITEMS[0]]
    assert fake._match(bn.SCHEMES_LEG, "kcc") == []


@pytest.mark.asyncio
async def test_each_leg_gets_its_own_query_union_free_text_vistaar_code():
    fake = _RealisticSeekerClient()
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        await bn.network_union_schemes("Kisan Credit Card")
    sent = _queries_by_leg(fake.calls)
    # The union leg keeps the farmer's words; the central leg gets the CODE.
    assert sent == {bn.SCHEMES_LEG: "Kisan Credit Card", bn.VISTAAR_LEG: "kcc"}


@pytest.mark.asyncio
async def test_scheme_discovery_returns_union_and_central_in_one_call():
    """The acceptance criterion: ONE call, BOTH sources. Impossible with a
    single shared query string — the union leg needs "crop insurance", the
    central leg needs "pmfby"."""
    fake = _RealisticSeekerClient()
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        parsed = json.loads(await bn.network_union_schemes("crop insurance"))
    by_title = {s["scheme_title"]: s for s in parsed}
    assert by_title["Cattle Insurance"]["source_network"] == "amul-union"
    assert by_title["Pradhan Mantri Fasal Bima Yojana"]["source_network"] == "bharat-vistaar"
    # Central schemes have no owning union — the key must not be faked.
    assert by_title["Pradhan Mantri Fasal Bima Yojana"].get("union") is None


@pytest.mark.asyncio
async def test_gujarati_phrasing_reaches_the_central_leg():
    """Production chat is mostly Gujarati; "પાક વીમો" must resolve to pmfby."""
    fake = _RealisticSeekerClient()
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        parsed = json.loads(await bn.network_union_schemes("પાક વીમો શું છે"))
    assert _queries_by_leg(fake.calls)[bn.VISTAAR_LEG] == "pmfby"
    assert any(s["source_network"] == "bharat-vistaar" for s in parsed)


@pytest.mark.asyncio
async def test_central_leg_is_skipped_when_no_scheme_code_resolves():
    """A bare "what schemes do I get" is not a central-scheme question. Sending
    the central leg a word it can never match is a guaranteed-empty ~2.2s round
    trip, so it must not be sent at all."""
    fake = _RealisticSeekerClient()
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        parsed = json.loads(await bn.network_union_schemes(""))
    assert list(_queries_by_leg(fake.calls)) == [bn.SCHEMES_LEG]
    assert {s["source_network"] for s in parsed} == {"amul-union"}


@pytest.mark.asyncio
async def test_union_filter_does_not_drop_vistaar_schemes():
    fake = _RealisticSeekerClient()
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        parsed = json.loads(await bn.network_union_schemes("crop insurance", union="banas"))
    unions = [s.get("union") for s in parsed if s["source_network"] == "amul-union"]
    assert unions == ["banas"]
    assert any(s["source_network"] == "bharat-vistaar" for s in parsed)


def test_central_scheme_leg_follows_vistaar_configuration():
    """Production must not fall back to the legacy MOA sandbox leg."""
    assert bn.VISTAAR_LEG == bn.settings.vistaar_leg


@pytest.mark.asyncio
async def test_dead_central_leg_is_flagged_unavailable_not_silently_dropped():
    """A failed leg must never render as a clean union-only answer — that is an
    infrastructure failure presented to the farmer as fact."""
    fake = _RealisticSeekerClient(
        errors={bn.VISTAAR_LEG: "timeout"}, dead_legs=[bn.VISTAAR_LEG]
    )
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_union_schemes("crop insurance")
    assert "Cattle Insurance" in out
    assert "temporarily unavailable" in out.lower()
    assert "central government schemes" in out


@pytest.mark.asyncio
async def test_dead_leg_with_no_error_entry_is_still_flagged():
    """The seeker omits `errors` for some failures and just nulls the result.
    A null on_search is not an empty catalogue."""
    fake = _RealisticSeekerClient(dead_legs=[bn.VISTAAR_LEG])
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_union_schemes("crop insurance")
    assert "temporarily unavailable" in out.lower()


@pytest.mark.asyncio
async def test_signed_beckn_error_callback_is_flagged_unavailable():
    fake = _FakeAsyncClient(
        {
            "results": {
                "amulschemes": {
                    "context": {"action": "on_search"},
                    "error": {"code": "AMUL_SOURCE_UNAVAILABLE", "message": "source unavailable"},
                }
            }
        }
    )
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_union_schemes("insurance")
    assert "temporarily unavailable" in out.lower()
    assert "No scheme data was found" not in out


@pytest.mark.asyncio
async def test_all_legs_dead_never_claims_no_schemes_exist():
    fake = _RealisticSeekerClient(
        errors={bn.SCHEMES_LEG: "timeout", bn.VISTAAR_LEG: "timeout"},
        dead_legs=[bn.SCHEMES_LEG, bn.VISTAAR_LEG],
    )
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_union_schemes("crop insurance")
    assert "temporarily unavailable" in out.lower()
    assert "No scheme data was found" not in out


@pytest.mark.asyncio
async def test_scheme_discovery_empty_on_both_legs_is_reported_as_empty():
    """A genuinely empty catalogue on healthy legs still says "none found" —
    the unavailable message must not swallow real misses."""
    fake = _RealisticSeekerClient(union_items=[], vistaar_items=[])
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_union_schemes("crop insurance")
    assert "No scheme data was found" in out
    assert "temporarily unavailable" not in out.lower()


@pytest.mark.asyncio
async def test_single_leg_wrapper_still_scopes_to_one_leg():
    fake = _FakeAsyncClient(_seeker_payload("amulvet", VET_ITEMS))
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        on_search = await bn._seeker_search("mastitis", bn.VET_LEG, user_id="u-1")
    assert fake.calls[0][1] == {"query": "mastitis", "legs": ["amulvet"], "user_id": "u-1"}
    assert bn._items(on_search)[0]["descriptor"]["name"] == "Mastitis care"


# ── the LLM-visible docstring must match what the tool actually does ─────────

def test_union_scheme_docstring_does_not_contradict_the_merge():
    """`get_union_scheme_data` used to promise "ONLY for dairy-union schemes /
    Do NOT use this for KCC, PM-KISAN, PMFBY" while the Beckn implementation
    that same call returns merged central schemes. The docstring is the model's
    contract and has to hold for BOTH flag states."""
    from agents.tools.union_schemes import get_union_scheme_data

    doc = " ".join((get_union_scheme_data.__doc__ or "").split())
    assert doc, "the tool has no LLM-visible description at all"
    lowered = doc.lower()
    assert "only for these dairy-union schemes" not in lowered
    assert "do not use this for central" not in lowered
    # It must positively acknowledge the merged behaviour.
    assert "central" in lowered


@pytest.mark.asyncio
@pytest.mark.parametrize("banned", ["Triazophos 40 EC", "Dichlorvos 76 EC", "DDVP 76 EC"])
async def test_vet_search_skips_banned_pesticides_before_limiting_results(banned):
    unsafe = {"descriptor": {"name": "Mung bean", "long_desc": banned}}
    safe = {"descriptor": {"name": "Tomato", "short_desc": "Inspect affected leaves."}}
    fake = _FakeAsyncClient(_seeker_payload("amulvet", [unsafe, safe]))
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_search_documents("tomato leaf curl", top_k=1)
    assert banned not in out
    assert "Mung bean" not in out
    assert "Inspect affected leaves." in out



def _big_union_catalogue(desc="Banas union યોજનાની scheme text. " * 140):
    """50 union schemes, ~220k chars: what a generic query returned in #651."""
    titles = ["Cattle Insurance", "Mineral Mixture", "Chaff Cutter", "Milking Machine"]
    return [
        {"id": f"banas-{i}", "descriptor": {"name": f"{titles[i % 4]} {i}", "long_desc": desc},
         "tags": [{"code": "union", "value": "banas"}]}
        for i in range(50)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["યોજનાઓ વિશે જણાવો", "બનાસ ડેરી યોજનાઓની માહિતી આપો", "Banas schemes", ""])
async def test_large_union_catalogue_becomes_a_short_list_for_a_generic_query(query):
    """amul-oan-api#651: a Gujarati or generic query matched every record and
    returned the whole catalogue (~210k chars) into the prompt. A generic word
    (a union name, "યોજનાઓ") must not narrow it to a few schemes silently."""
    # The live union leg answers a query with no ASCII words with every record.
    fake = _FakeAsyncClient(_seeker_payload("amulschemes", _big_union_catalogue()))
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_union_schemes(query, union="banas")
    assert len(out) < bn.SCHEME_RESULT_MAX_CHARS + 600
    records = json.loads(out.split("\n\nNOTE: ")[0])
    assert len(records) == 50 and all("description" not in r for r in records)
    assert "list of the union's 50 schemes" in out
    assert "None of their titles matched" not in out


@pytest.mark.asyncio
async def test_large_union_catalogue_narrows_to_the_named_scheme_and_says_so():
    fake = _FakeAsyncClient(_seeker_payload("amulschemes", _big_union_catalogue("Scheme text. " * 60)))
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_union_schemes("mineral mixture", union="banas")
    records = json.loads(out.split("\n\nNOTE: ")[0])
    assert records and all(r["scheme_title"].startswith("Mineral Mixture") for r in records)
    assert "the union has" in out and "other schemes" in out


@pytest.mark.asyncio
async def test_central_record_is_kept_first_when_union_results_are_cut():
    """Review of #651: "Kisan Credit Card" resolves to kcc, and union records
    matching "card" in their text must not push the KCC record out."""
    union = _big_union_catalogue("Show your card at the society. " * 140)
    fake = _RealisticSeekerClient(union_items=union)
    fake._match = lambda leg, q: union if leg == bn.SCHEMES_LEG else [
        it for it in VISTAAR_SCHEME_ITEMS if it["id"] == q
    ]
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_union_schemes("Kisan Credit Card", union="banas")
    records = json.loads(out.split("\n\nNOTE: ")[0])
    assert records[0]["scheme_title"] == "Kisan Credit Card"
    assert len(out) < bn.SCHEME_RESULT_MAX_CHARS + 600
    # No union scheme "matches" through a word of the central scheme's name.
    assert all("description" not in r for r in records[1:])


@pytest.mark.asyncio
@pytest.mark.parametrize("union_text", ["Show your card at the society. ", "Example union text. "])
async def test_central_record_keeps_its_full_text_when_union_rows_are_cut(union_text):
    """Re-review of #651: union rows were cut AFTER the central record had been
    shortened to an even share, leaving KCC with 512 of 6,200 chars."""
    kcc_text = "Kisan Credit Card details. " * 230
    kcc = [{"id": "kcc", "descriptor": {"name": "Kisan Credit Card", "long_desc": kcc_text}, "tags": []}]
    union = _big_union_catalogue(union_text * 140)
    fake = _RealisticSeekerClient(union_items=union)
    fake._match = lambda leg, q: union if leg == bn.SCHEMES_LEG else [it for it in kcc if it["id"] == q]
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_union_schemes("Kisan Credit Card", union="banas")
    records = json.loads(out.split("\n\nNOTE: ")[0])
    assert records[0]["description"] == kcc_text
    assert len(out) < bn.SCHEME_RESULT_MAX_CHARS + 600


@pytest.mark.asyncio
async def test_result_under_the_budget_keeps_full_descriptions():
    """Review of #651: a matched scheme lost its eligibility/amount tail to a
    fixed cut even though the result was far under the budget."""
    long_desc = "Eligibility and documents. " * 200 + "Amount: Rs 50,000 per animal."
    items = [{"id": "banas-cattle", "descriptor": {"name": "Cattle Insurance", "long_desc": long_desc},
              "tags": [{"code": "union", "value": "banas"}]}]
    fake = _FakeAsyncClient(_seeker_payload("amulschemes", items))
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_union_schemes("cattle insurance", union="banas")
    assert json.loads(out)[0]["description"] == long_desc


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", ["Mineral Mixture 13", " mineral mixture13 "])
async def test_exact_union_title_returns_only_that_scheme_in_full(asked):
    """"Mineral Mixture 13" tied with the other "Mineral Mixture n" titles,
    because words of 1-2 characters are ignored."""
    union = _big_union_catalogue()
    fake = _FakeAsyncClient(_seeker_payload("amulschemes", union))
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_union_schemes(asked, union="banas")
    assert [r["scheme_title"] for r in json.loads(out)] == ["Mineral Mixture 13"]
    assert json.loads(out)[0]["description"] == union[13]["descriptor"]["long_desc"]


@pytest.mark.asyncio
async def test_cut_union_list_says_first_n_of_all():
    """A large central record leaves room for only part of the union list; the
    note must not say "list of the union's 50 schemes" AND "47 more"."""
    kcc = [{"id": "kcc", "descriptor": {"name": "Kisan Credit Card", "long_desc": "KCC text. " * 1100}, "tags": []}]
    union = _big_union_catalogue()
    fake = _RealisticSeekerClient(union_items=union)
    fake._match = lambda leg, q: union if leg == bn.SCHEMES_LEG else [it for it in kcc if it["id"] == q]
    with patch.object(bn.httpx, "AsyncClient", return_value=fake):
        out = await bn.network_union_schemes("Kisan Credit Card", union="banas")
    shown = len(json.loads(out.split("\n\nNOTE: ")[0])) - 1
    assert 0 < shown < 50
    assert f"the first {shown} of the union's 50 schemes" in out
    assert "more union schemes" not in out
