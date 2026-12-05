import asyncio
import json
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, TypeVar

from agents.tools.farmer import normalize_phone_to_mobile
from agents.tools.beckn.amul import (
    animal_cache_entries,
    fetch_animal_profile,
    fetch_authenticated_farmers_timed,
    fetch_banas_visits,
    fetch_cvcc_health,
    search_ai_technicians_timed,
)
from agents.tools.models.animal import AnimalModel
from agents.tools.models.banas_visit import (
    BanasLabReportModel,
    BanasMedicineModel,
    BanasOperatedVisitModel,
)
from agents.tools.models.cvcc import (
    CvccDewormingModel,
    CvccHealthResponseModel,
    CvccTreatmentMedicineModel,
    CvccTreatmentModel,
    CvccVaccinationModel,
)
from agents.tools.models.farmer import FarmerModel
from agents.tools.models.union import (
    UNION_BANNED_MESSAGE,
    UnionName,
    canonical_union_name,
    is_ai_call_banned_union,
)
from agents.tools.response_cache import prefetched
from agents.tools.telemetry import reason
from app.observability import get_langfuse_client
import logging

from app.logging_setup import log_every
from helpers.utils import get_logger


logger = get_logger(__name__)
_LookupResult = TypeVar("_LookupResult")

# Banas operated visits rendered into the chat prompt (amul-oan-api#651).
MAX_VISITS_PER_ANIMAL = 3
MAX_VISITS_TOTAL = 40

# The farmer_context step (amul-telemetry telemetry/turn.v1.yaml): one per built
# context, with how many of each provider's lookups answered (amul.<provider>_ok)
# and how many failed (amul.<provider>_failed). Any failure makes it unavailable,
# level ERROR, with the first reason per provider. A lookup that answered "not
# found" answered.
LOOKUP_PROVIDERS = ("farmer", "ai_technicians", "animal_profile", "banas_visits", "cvcc")
_PROVIDER_OF_LABEL = {
    "animal profile": "animal_profile",
    "Banas operated visits": "banas_visits",
    "CVCC health history": "cvcc",
}
_MESSAGE_CHARS = 300


@dataclass
class _Lookups:
    ok: dict[str, int] = field(default_factory=dict)
    failed: dict[str, int] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    found: bool = True

    def record(self, provider: str, failure: str | None = None) -> None:
        counts = self.ok if failure is None else self.failed
        counts[provider] = counts.get(provider, 0) + 1
        if failure is not None:
            self.reasons.setdefault(provider, failure)

    def status(self) -> str:
        if self.failed:
            return "unavailable"
        return "success" if self.found else "no_result"

    def metadata(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {"amul.tool_status": self.status()}
        for provider in LOOKUP_PROVIDERS:
            if provider in self.ok or provider in self.failed:
                metadata[f"amul.{provider}_ok"] = self.ok.get(provider, 0)
                metadata[f"amul.{provider}_failed"] = self.failed.get(provider, 0)
        return metadata

    def status_message(self) -> str:
        return "; ".join(
            f"{provider} {self.failed[provider]} of {self.failed[provider] + self.ok.get(provider, 0)} failed: "
            f"{self.reasons[provider]}"
            for provider in LOOKUP_PROVIDERS
            if provider in self.failed
        )[:_MESSAGE_CHARS]


_lookups: ContextVar[_Lookups | None] = ContextVar("farmer_context_lookups", default=None)


def _record_lookup(provider: str, failure: str | None = None) -> None:
    lookups = _lookups.get()
    if lookups is not None:
        lookups.record(provider, failure)


def _report_lookups(step: Any, lookups: _Lookups) -> None:
    try:
        if lookups.failed:
            step.update(metadata=lookups.metadata(), level="ERROR", status_message=lookups.status_message())
        else:
            step.update(metadata=lookups.metadata())
    except Exception as exc:
        logger.debug("farmer_context step not recorded: %s", exc)


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def _add_field(lines: list[str], label: str, value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str) and value == "":
        return False
    if isinstance(value, list) and len(value) == 0:
        return False
    lines.append(f"- **{label}:** {_format_value(value)}")
    return True


def _append_section(lines: list[str], title: str, fields: list[tuple[str, Any]]) -> None:
    section_lines: list[str] = []
    for label, value in fields:
        _add_field(section_lines, label, value)
    if not section_lines:
        return
    lines.append("")
    lines.append(title)
    lines.extend(section_lines)


def _collect_farmer_unions(farmers: list[FarmerModel]) -> list[str]:
    seen: set[str] = set()
    unions: list[str] = []
    for farmer in farmers:
        normalized_union = (farmer.union_name or "").strip().lower()
        if not normalized_union or normalized_union in seen:
            continue
        seen.add(normalized_union)
        unions.append(normalized_union)
    return unions


def _collect_farmer_location(farmers: list[FarmerModel]) -> dict[str, str]:
    """Return only profile location fields that are unambiguous across accounts.

    A mobile can represent household members in different villages. District is
    still useful when every populated record agrees, but village is withheld when
    the records disagree. A village is paired with a district only when at least
    one source record carries that pair; fields from separate records are never
    combined into an invented location.

    These fields are already rendered into the prompt markdown; this lifts them
    into structured deps so the mandi/weather tools can key off them instead of
    hardcoding Anand.
    """
    locations = [
        {
            "district": (farmer.district or "").strip(),
            "village": (farmer.village or farmer.society_name or "").strip(),
            "state": (farmer.state or "").strip(),
        }
        for farmer in farmers
    ]
    locations = [location for location in locations if any(location.values())]
    if not locations:
        return {}

    districts = {
        location["district"].casefold(): location["district"]
        for location in locations
        if location["district"]
    }
    if len(districts) > 1:
        return {}

    result: dict[str, str] = {}
    district_key = next(iter(districts), "")
    if district_key:
        result["district"] = districts[district_key]

    villages = {
        location["village"].casefold(): location["village"]
        for location in locations
        if location["village"]
    }
    if len(villages) == 1:
        village_key = next(iter(villages))
        # With a known district, require one record to substantiate the complete
        # pair. Without a district, a unanimous village is still useful by itself.
        if not district_key or any(
            location["district"].casefold() == district_key
            and location["village"].casefold() == village_key
            for location in locations
        ):
            result["village"] = villages[village_key]

    states = {
        location["state"].casefold(): location["state"]
        for location in locations
        if location["state"]
    }
    if len(states) == 1:
        state_key = next(iter(states))
        if not district_key or any(
            location["district"].casefold() == district_key
            and location["state"].casefold() == state_key
            for location in locations
        ):
            result["state"] = states[state_key]

    return result


def _append_farmer_markdown(lines: list[str], farmer: FarmerModel, index: int) -> None:
    lines.append("")
    lines.append(f"## Farmer {index}")
    profile_fields = [
        ("Farmer name", farmer.display_farmer_name),
        ("Mobile number", farmer.mobile_number),
        ("Farmer code", farmer.farmer_code),
        ("Society name", farmer.display_society_name),
        ("Society code", farmer.society_code),
        ("Union name", farmer.union_name),
        ("Union code", farmer.union_code),
        ("Village", farmer.village),
        ("Sub-district", farmer.sub_district),
        ("District", farmer.district),
        ("State", farmer.state),
    ]
    herd_fields = [
        ("Total animals", farmer.total_animals),
        ("Total cows", farmer.total_cow),
        ("Total buffalo", farmer.total_buffalo),
        ("Total milking animals", farmer.total_milking_animals),
        ("Non-pregnant milking animals", farmer.non_pregnant_milking_animals),
        ("Pregnant milking animals", farmer.pregnant_milking_animals),
    ]
    milk_fields = [
        ("Average cow milk per day", farmer.avg_milk_per_day_cow),
        ("Average buffalo milk per day", farmer.avg_milk_per_day_buffalo),
        ("Cow SNF", farmer.cow_snf),
        ("Cow fat", farmer.cow_fat),
        ("Buffalo SNF", farmer.buff_snf),
        ("Buffalo fat", farmer.buff_fat),
    ]
    for label, value in profile_fields:
        _add_field(lines, label, value)
    _append_section(lines, "### Herd summary", herd_fields)
    _append_section(lines, "### Milk metrics", milk_fields)


def _fetched_age_hours(value: str | None) -> float | None:
    """Hours since an ISO fetch stamp, for the freshness lines below."""
    if not value:
        return None
    try:
        fetched_at = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (datetime.now(timezone.utc) - fetched_at.astimezone(timezone.utc)).total_seconds() / 3600


async def _get_ai_technicians_for_farmer(
    farmer: FarmerModel,
    *,
    force_refresh: bool = False,
) -> tuple[list[str] | None, str | None, str | None]:
    """Technician lines, an error, and when the list was fetched or last tried.

    The stamp is the cached response's own fetch time on a hit (issue 598),
    and the attempt time on a failure: failures are never cached, so a later
    request retries the lookup.
    """
    if not farmer.union_code or not farmer.society_code:
        return None, "AI technician lookup skipped because union code or society code is missing.", None

    # Directed search/on_search transaction to the single Amul BPP. The union
    # and society values came from the authenticated farmer callback, never
    # from a model tool argument.
    tried_at = datetime.now(timezone.utc).isoformat()
    try:
        technicians, fetched_at = await search_ai_technicians_timed(
            union_code=farmer.union_code,
            society_code=farmer.society_code,
            force_refresh=force_refresh,
        )
    except Exception as exc:
        log_every(
            logger, logging.WARNING, "ai_technician_beckn_lookup_failed", 300.0,
            "AI technician Beckn lookup failed: %s", exc,
            extra={"event": "ai_technician_lookup_failed", "step": "farmer_context", "error_type": type(exc).__name__},
        )
        _record_lookup("ai_technicians", reason(exc))
        return None, "AI technician details could not be fetched right now.", tried_at
    if technicians is None:
        _record_lookup("ai_technicians", "no answer")
        return None, "AI technician details could not be fetched right now.", tried_at
    _record_lookup("ai_technicians")

    if not technicians:
        return [], None, fetched_at

    unique_technicians: dict[str, str] = {}
    for technician in technicians:
        display_name = technician.display_full_name or technician.fullName
        key = technician.userId or f"{display_name}|{technician.mobileNumber}"
        if key in unique_technicians:
            continue
        unique_technicians[key] = (
            f"- **Name:** {display_name} | "
            f"**Mobile number:** {technician.mobileNumber} | "
            f"**user_id:** {technician.userId}"
        )

    return list(unique_technicians.values()), None, fetched_at


_TechnicianLookup = Callable[
    [FarmerModel], Awaitable[tuple[list[str] | None, str | None, str | None]]
]


async def _append_ai_technicians_markdown(
    lines: list[str],
    farmer: FarmerModel,
    lookup: _TechnicianLookup = _get_ai_technicians_for_farmer,
) -> None:
    lines.append("")
    if is_ai_call_banned_union(farmer.union_name):
        logger.info(
            "Skipping AI technician lookup; union is banned from AI-call booking union=%s",
            farmer.union_name,
        )
        lines.append("### AI call booking")
        lines.append("- AI call booking is not allowed for this union.")
        lines.append(f"- Tell the farmer: `{UNION_BANNED_MESSAGE}`")
        lines.append("- Do not ask which technician they want. Do not call `create_ai_call`.")
        return

    lines.append("### Available AI technicians")

    technician_lines, error_message, fetched_at = await lookup(farmer)
    if error_message:
        lines.append(f"- {error_message}")
        if fetched_at:
            lines.append(
                f"- **AI technician lookup last tried at:** {fetched_at}. A later request "
                "retries this lookup. Do not say the society has no technicians."
            )
        return

    if fetched_at:
        lines.append(f"- **AI technician list fetched at:** {fetched_at}")

    if technician_lines == []:
        lines.append("- No AI technicians were found for this society.")
        return

    lines.append(
        "- Use these details when the user wants to book an AI call. Show only name and mobile number to the user, but use the mapped `user_id` when calling `create_ai_call`."
    )
    lines.extend(technician_lines)


async def _ai_technician_sections(farmers: list[FarmerModel]) -> list[list[str]]:
    """Each account's AI-technician markdown, in account order.

    The searches run at once, not one account after another: each is its own
    Beckn round trip. Accounts on the same union and society (a mobile's cow
    and buffalo accounts, say) share one search, as one after another the
    second was normally a response-cache hit.
    """
    searches: dict[tuple[str | None, str | None], asyncio.Future] = {}

    def lookup(farmer: FarmerModel) -> asyncio.Future:
        key = (farmer.union_code, farmer.society_code)
        if key not in searches:
            searches[key] = asyncio.ensure_future(_get_ai_technicians_for_farmer(farmer))
        return searches[key]

    async def section(farmer: FarmerModel) -> list[str]:
        lines: list[str] = []
        await _append_ai_technicians_markdown(lines, farmer, lookup)
        return lines

    return list(await asyncio.gather(*(section(farmer) for farmer in farmers)))


@dataclass(frozen=True)
class FarmerContextBundle:
    """Prompt markdown plus the structured facts tools and gates read.

    ``found`` is False when the mobile resolved to no farmer record; callers
    use it to hide farmer-only tools and tell the agent what it cannot do.
    """
    markdown: str
    unions: list[str] = field(default_factory=list)
    location: dict[str, str] = field(default_factory=dict)
    found: bool = False


def _not_found_context(mobile: str) -> FarmerContextBundle:
    return FarmerContextBundle(
        markdown=(
            "# Farmer Context\n\n"
            f"No farmer information found for mobile number `{mobile}`."
        ),
    )


async def get_farmer_context_bundle_by_mobile(
    mobile_number: str,
) -> FarmerContextBundle:
    """Return prompt markdown, union names, structured location and ``found``.

    ``location`` is {district, village, state} (possibly empty) and exists
    so tools can read the farmer's location. It is deliberately NOT parsed back
    out of the markdown: the markdown is a prompt, not an API.

    The build is the turn's farmer_context step: how its lookups went.
    """
    lookups = _Lookups()
    token = _lookups.set(lookups)
    try:
        client = get_langfuse_client()
        if client is None:
            return await _build_farmer_context_bundle(mobile_number, lookups)
        with client.start_as_current_observation(name="farmer_context", as_type="span") as step:
            try:
                return await _build_farmer_context_bundle(mobile_number, lookups)
            finally:
                _report_lookups(step, lookups)
    finally:
        _lookups.reset(token)


async def _build_farmer_context_bundle(mobile_number: str, lookups: _Lookups) -> FarmerContextBundle:
    mobile = normalize_phone_to_mobile(mobile_number) or mobile_number
    try:
        farmers, profile_fetched_at = await fetch_authenticated_farmers_timed(mobile)
    except Exception as exc:
        lookups.record("farmer", reason(exc))
        raise
    lookups.record("farmer")

    if not farmers:
        lookups.found = False
        return _not_found_context(mobile)

    farmer_unions = _collect_farmer_unions(farmers)
    farmer_location = _collect_farmer_location(farmers)

    lines = [
        "# Farmer Context",
        "",
        "This context is built from farmer records fetched by mobile number and animal records fetched by each farmer tag number.",
        "",
        f"- **Requested mobile number:** `{mobile}`",
        f"- **Matched farmer records:** {len(farmers)}",
    ]
    # When this context's profile was fetched, from the response cache's own
    # stamp (issue 598): the agent could not tell a fresh context from a
    # hours-old cached one without it.
    if profile_fetched_at:
        age_hours = _fetched_age_hours(profile_fetched_at)
        fetched_line = f"- **Farmer profile fetched at:** {profile_fetched_at}"
        if age_hours is not None:
            fetched_line += f" ({round(age_hours, 1)} hours ago)"
        lines.append(fetched_line)
    else:
        lines.append(
            "- **Farmer profile fetched at:** not recorded "
            "(cached before fetch times were recorded)"
        )
    header_end = len(lines)
    # Union scheme discovery is already an on_search tool in network mode.
    # Do not bypass the BPP by preloading the same Redis catalog directly into
    # context; the agent fetches it only when the farmer actually asks.

    technician_sections = await _ai_technician_sections(farmers)
    farmer_animals: list[list[tuple[Any, ...]]] = []
    # One MGET for every tag's cached records, instead of a GET per record
    # fanned out across pooled connections. Cache misses still fetch per tag.
    async with prefetched(_animal_cache_entries(farmers)):
        for farmer in farmers:
            tags = farmer.animal_tags or []
            canonical_union = canonical_union_name(farmer.union_name)
            include_banas_visit = canonical_union == UnionName.BANAS.value
            include_cvcc_health = canonical_union == UnionName.KAIRA.value
            animal_contexts = await asyncio.gather(
                *(
                    _get_animal_context_bundle(
                        tag,
                        include_banas_visit,
                        include_cvcc_health,
                        farmer.union_name,
                        farmer.union_code,
                    )
                    for tag in tags
                )
            )
            farmer_animals.append(list(animal_contexts))

    # Visits are capped across ALL records on the mobile: rendering every visit
    # overflowed Gemma's context (amul-oan-api#651).
    all_visits = [visits for animals in farmer_animals for _, _, visits, _ in animals]
    kept_visits = iter(_recent_visits(all_visits))
    total_visits = sum(len(visits or []) for visits in all_visits)
    shown_visits = 0

    for index, farmer in enumerate(farmers, start=1):
        _append_farmer_markdown(lines, farmer, index)
        lines.extend(technician_sections[index - 1])

        tags = farmer.animal_tags or []
        lines.append("")
        lines.append("### Animal tags")
        if not tags:
            lines.append("- No animal tags found for this farmer.")
            continue

        lines.append(f"- **Animal tags:** {', '.join(tags)}")
        for tag, animal, banas_visits, cvcc_health in farmer_animals[index - 1]:
            kept = next(kept_visits)
            shown_visits += len(kept)
            _append_animal_markdown(
                lines,
                tag,
                animal,
                kept,
                cvcc_health,
                omitted_visits=len(banas_visits or []) - len(kept),
            )

    if shown_visits < total_visits:
        lines.insert(
            header_end,
            f"- **Operated visits:** only the {shown_visits} most recent of {total_visits} are listed "
            f"(at most {MAX_VISITS_PER_ANIMAL} per animal). An animal with an \"Older operated visits "
            "not shown\" line has more visits than listed: never say that animal has no other visits.",
        )

    return FarmerContextBundle(
        markdown="\n".join(lines),
        unions=farmer_unions,
        location=farmer_location,
        found=True,
    )


def _format_medicines(medicines: list[BanasMedicineModel] | None) -> str | None:
    if not medicines:
        return None
    parts = []
    for medicine in medicines:
        if medicine.medicine_name is None:
            continue
        detail = medicine.medicine_name
        if medicine.stock is not None and medicine.uom_doctor:
            detail = f"{detail} ({medicine.stock:g} {medicine.uom_doctor})"
        parts.append(detail)
    return "; ".join(parts) if parts else None


def _format_lab_reports(lab_reports: list[BanasLabReportModel] | None) -> str | None:
    if not lab_reports:
        return None
    parts = []
    for report in lab_reports:
        if report.sample_name is None and report.remarks is None:
            continue
        detail = report.sample_name or "lab report"
        if report.remarks:
            detail = f"{detail} ({report.remarks})"
        parts.append(detail)
    return "; ".join(parts) if parts else None


def _format_ailments(visit: BanasOperatedVisitModel) -> str | None:
    ailments = [
        ailment
        for ailment in [visit.ailment_1, visit.ailment_2, visit.ailment_3]
        if ailment and ailment != "-"
    ]
    return "; ".join(ailments) if ailments else None


def _format_cvcc_medicines(
    medicines: list[CvccTreatmentMedicineModel] | None,
) -> str | None:
    if not medicines:
        return None
    parts = []
    for medicine in medicines:
        if medicine.medicine_name is None:
            continue
        detail = medicine.medicine_name
        if medicine.medicine_dose and medicine.medicine_route:
            detail = f"{detail} ({medicine.medicine_dose}, {medicine.medicine_route})"
        elif medicine.medicine_dose:
            detail = f"{detail} ({medicine.medicine_dose})"
        parts.append(detail)
    return "; ".join(parts) if parts else None


def _format_cvcc_treatments(
    treatments: list[CvccTreatmentModel] | None,
) -> str | None:
    if not treatments:
        return None
    parts = []
    for treatment in treatments:
        detail_parts = [
            part
            for part in [
                treatment.treatment_date,
                treatment.symptom,
                treatment.treatment,
            ]
            if part
        ]
        medicines = _format_cvcc_medicines(treatment.medicine)
        if medicines:
            detail_parts.append(f"medicines: {medicines}")
        if detail_parts:
            parts.append(" | ".join(detail_parts))
    return " || ".join(parts) if parts else None


def _format_cvcc_vaccinations(
    vaccinations: list[CvccVaccinationModel] | None,
) -> str | None:
    if not vaccinations:
        return None
    parts = []
    for vaccination in vaccinations:
        detail_parts = [
            part
            for part in [
                vaccination.vaccination_date,
                vaccination.vaccine_name,
                vaccination.vaccine_for_disease,
            ]
            if part
        ]
        if detail_parts:
            parts.append(" | ".join(detail_parts))
    return " || ".join(parts) if parts else None


def _format_cvcc_deworming(
    deworming_records: list[CvccDewormingModel] | None,
) -> str | None:
    if not deworming_records:
        return None
    parts = []
    for deworming in deworming_records:
        detail_parts = [
            part
            for part in [
                deworming.deworming_date,
                deworming.dewormer_name,
                deworming.dewormer_dose,
            ]
            if part
        ]
        if detail_parts:
            parts.append(" | ".join(detail_parts))
    return " || ".join(parts) if parts else None


# Visit dates seen from Banas: note/schedule/entry "DD.MM.YYYY HH:MM", report
# "M/D/YYYY h:mm:ss AM". ISO forms are accepted too.
_VISIT_TIME_FORMATS = (
    "%d.%m.%Y %H:%M",
    "%d.%m.%Y %H:%M:%S",
    "%d.%m.%Y",
    "%m/%d/%Y %I:%M:%S %p",
)


def _parse_visit_time(value: str | None) -> datetime | None:
    if not value:
        return None
    value = value.strip()
    for fmt in _VISIT_TIME_FORMATS:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(value).replace(tzinfo=None)
    except ValueError:
        return None


def _visit_sort_key(visit: BanasOperatedVisitModel) -> tuple[bool, datetime]:
    """Newest first under reverse=True; undated visits sort last, in source order."""
    for value in (
        visit.visit_note_date,
        visit.visit_schedule_date,
        visit.entry_time,
        visit.visit_allocation_date,
        visit.report_date,
    ):
        parsed = _parse_visit_time(value)
        if parsed is not None:
            return True, parsed
    return False, datetime.min


def _recent_visits(
    visit_lists: list[list[BanasOperatedVisitModel] | None],
) -> list[list[BanasOperatedVisitModel]]:
    """The visits to render for each animal, newest first: at most
    MAX_VISITS_PER_ANIMAL per animal and MAX_VISITS_TOTAL over all of them."""
    per_animal = [
        sorted(visits or [], key=_visit_sort_key, reverse=True)[:MAX_VISITS_PER_ANIMAL]
        for visits in visit_lists
    ]
    candidates = [
        (animal, visit) for animal, visits in enumerate(per_animal) for visit in visits
    ]
    candidates.sort(key=lambda c: _visit_sort_key(c[1]), reverse=True)
    keep = {id(visit) for _, visit in candidates[:MAX_VISITS_TOTAL]}
    return [[visit for visit in visits if id(visit) in keep] for visits in per_animal]


def _append_banas_visit_markdown(
    lines: list[str],
    visits: list[BanasOperatedVisitModel] | None,
    omitted: int = 0,
) -> None:
    if not visits and not omitted:
        return

    lines.append("")
    lines.append("#### Operated visits (most recent first)")
    if omitted:
        lines.append(f"- **Older operated visits not shown:** {omitted}")
    for index, visit in enumerate(visits or [], start=1):
        lines.append("")
        lines.append(f"##### Visit {index}")
        visit_fields = [
            ("Visit code", visit.visit_code),
            ("Visit status", visit.visit_status),
            ("Visit note date", visit.visit_note_date),
            ("Visit schedule date", visit.visit_schedule_date),
            ("Visit allocation date", visit.visit_allocation_date),
            ("Entry time", visit.entry_time),
            ("Visit response time", visit.visit_response_time),
            ("Disease", visit.disease_name or visit.disease),
            ("Disease group", visit.disease_group),
            ("Ailments", _format_ailments(visit)),
            ("Species", visit.species_name),
            ("Milk status", visit.milk_status),
            ("Primary doctor name", visit.primary_doctor_name),
            ("Doctor mobile", visit.doctor_mobile),
            ("Driver name", visit.driver_name),
            ("Payment mode", visit.payment_mode),
            ("Payment comment", visit.payment_comment),
            ("Vet centre name", visit.vet_centre_name),
            ("Prognosis details", visit.prognosis_details),
            ("Medicines", _format_medicines(visit.medicines)),
            ("Lab reports", _format_lab_reports(visit.lab_reports)),
            ("Report date", visit.report_date),
        ]
        for label, value in visit_fields:
            _add_field(lines, label, value)


def _append_cvcc_health_markdown(
    lines: list[str], cvcc_health: CvccHealthResponseModel | None
) -> None:
    if cvcc_health is None or cvcc_health.data is None:
        return

    data = cvcc_health.data
    lines.append("")
    lines.append("#### CVCC health details")
    cvcc_fields = [
        ("CVCC status", cvcc_health.msg),
        ("Tag", data.tag),
        ("Animal type", data.animal_type),
        ("Breed", data.breed),
        ("Milking stage", data.milking_stage),
        ("Pregnancy stage", data.pregnancy_stage),
        ("Lactation", data.lactation),
        ("Milk yield", data.milk_yield),
        ("Farmer mobile number", data.farmer_mobile_number),
        ("Farmer id", data.farmer_id),
        ("Collar belt", data.collar_belt),
        ("Treatments", _format_cvcc_treatments(data.treatment)),
        ("Vaccinations", _format_cvcc_vaccinations(data.vaccination)),
        ("Deworming", _format_cvcc_deworming(data.deworming)),
    ]
    for label, value in cvcc_fields:
        _add_field(lines, label, value)


def _append_animal_markdown(
    lines: list[str],
    tag: str,
    animal: AnimalModel | None,
    banas_visits: list[BanasOperatedVisitModel] | None = None,
    cvcc_health: CvccHealthResponseModel | None = None,
    omitted_visits: int = 0,
) -> None:
    lines.append("")
    lines.append(f"### Animal {tag}")
    if animal is None:
        lines.append("- No animal data found for this tag.")
    else:
        animal_fields = [
            ("Tag number", animal.tag_number),
            ("Animal type", animal.animal_type),
            ("Animal name", animal.animal_name),
            ("Breed", animal.breed),
            ("Milking stage", animal.milking_stage),
            ("Pregnancy stage", animal.pregnancy_stage),
            ("Date of birth", animal.date_of_birth),
            ("Lactation number", animal.lactation_no),
            (
                "Last breeding activity",
                json.dumps(animal.last_breeding_activity, ensure_ascii=False)
                if animal.last_breeding_activity is not None
                else None,
            ),
            (
                "Last health activity",
                json.dumps(animal.last_health_activity, ensure_ascii=False)
                if animal.last_health_activity is not None
                else None,
            ),
        ]
        for label, value in animal_fields:
            _add_field(lines, label, value)
    _append_banas_visit_markdown(lines, banas_visits, omitted_visits)
    _append_cvcc_health_markdown(lines, cvcc_health)


async def _fetch_or_none(
    label: str,
    union_name: str | None,
    coro: Awaitable[_LookupResult],
) -> _LookupResult | None:
    try:
        result = await coro
    except Exception as exc:
        logger.warning(
            "Beckn %s lookup failed while building farmer context union=%s: %s",
            label,
            union_name,
            exc,
        )
        _record_lookup(_PROVIDER_OF_LABEL.get(label, label), reason(exc))
        return None
    _record_lookup(_PROVIDER_OF_LABEL.get(label, label))
    return result


def _animal_cache_entries(farmers: list[FarmerModel]) -> list:
    """The response-cache entries the animal gather below reads, in one list."""
    entries = []
    for farmer in farmers:
        union = canonical_union_name(farmer.union_name)
        for tag in farmer.animal_tags or []:
            entries += animal_cache_entries(
                tag,
                farmer.union_code,
                banas=union == UnionName.BANAS.value and bool(farmer.union_code),
                cvcc=union == UnionName.KAIRA.value and bool(farmer.union_code),
            )
    return entries


async def _no_extra_animal_record() -> None:
    return None


async def _get_animal_context_bundle(
    tag: str,
    include_banas_visit: bool,
    include_cvcc_health: bool,
    union_name: str | None,
    union_code: str | None,
) -> tuple[
    str,
    AnimalModel | None,
    list[BanasOperatedVisitModel] | None,
    CvccHealthResponseModel | None,
]:
    animal, banas_visits, cvcc_health = await asyncio.gather(
        _fetch_or_none(
            "animal profile",
            union_name,
            fetch_animal_profile(tag, union_code=union_code),
        ),
        _fetch_or_none(
            "Banas operated visits",
            union_name,
            fetch_banas_visits(tag, union_code=union_code),
        )
        if include_banas_visit and union_code
        else _no_extra_animal_record(),
        _fetch_or_none(
            "CVCC health history",
            union_name,
            fetch_cvcc_health(tag, union_code=union_code),
        )
        if include_cvcc_health and union_code
        else _no_extra_animal_record(),
    )
    return tag, animal, banas_visits, cvcc_health
