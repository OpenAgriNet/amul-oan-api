"""Transport and cache models for Beckn farmer-profile data.

These camelCase records deliberately remain separate from
``agents.tools.models.farmer.FarmerModel``, the normalized snake_case domain model. They
live beside that model so the two representations and their conversion boundary
are explicit instead of being split between ``app.models`` and ``agents.models``.
"""
from datetime import datetime, timezone
from typing import Any, List, Optional, Union

from pydantic import BaseModel, ConfigDict


class AnimalRecord(BaseModel):
    """Canonical animal record normalized from the Beckn provider payload."""

    model_config = ConfigDict(extra="allow")

    tagNumber: Optional[str] = None
    animalType: Optional[str] = None
    # The farmer's own name for the animal, as the cattle API returns it (lowercased);
    # few farmers set one. A record cached before this gets it when its animals are next
    # fetched in full (the refresh interval).
    animalName: Optional[str] = None
    breed: Optional[str] = None
    milkingStage: Optional[str] = None
    pregnancyStage: Optional[str] = None
    dateOfBirth: Optional[str] = None
    lactationNo: Optional[Union[int, str]] = None
    # An object (AI date, bull id, ...) on most records, a flat string on some.
    lastBreedingActivity: Optional[Any] = None
    lastHealthActivity: Optional[Any] = None


class FarmerRecord(BaseModel):
    """Single farmer transport record accepting camelCase and snake_case keys."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    farmerName: Optional[str] = None
    farmerGujaratiName: Optional[str] = None
    societyName: Optional[str] = None
    societyGujaratiName: Optional[str] = None
    farmerCode: Optional[str] = None
    totalAnimals: Optional[int] = None
    tagNo: Optional[str] = None
    tagNumbers: Optional[str] = None
    # Per-animal records, filled by the background refresh when the voice route
    # is on: voice answers AI/breeding history questions from them.
    animals: List[AnimalRecord] = []

    @classmethod
    def model_validate(cls, obj, **kwargs):
        """Map normalized ``FarmerModel`` dumps back to the transport shape."""
        if isinstance(obj, dict):
            mapped = dict(obj)
            snake_to_camel = {
                "sub_district": "subDistrict",
                "union_name": "unionName",
                "union_code": "unionCode",
                "farmer_name": "farmerName",
                "farmer_gujarati_name": "farmerGujaratiName",
                "society_name": "societyName",
                "society_gujarati_name": "societyGujaratiName",
                "society_code": "societyCode",
                "mobile_number": "mobileNumber",
                "farmer_code": "farmerCode",
                "avg_milk_per_day_cow": "avgMilkPerDayCow",
                "avg_milk_per_day_buffalo": "avgMilkPerDayBuff",
                "cow_snf": "cowSnf",
                "cow_fat": "cowFat",
                "buff_snf": "buffSnf",
                "buff_fat": "buffFat",
                "total_animals": "totalAnimals",
                "total_cow": "cow",
                "total_buffalo": "buffalo",
                "total_milking_animals": "totalMilkingAnimals",
                "non_pregnant_milking_animals": "Non Pregnant Milk",
                "pregnant_milking_animals": "Pregnant Milk",
            }
            for snake, camel in snake_to_camel.items():
                if snake in mapped and camel not in mapped:
                    mapped[camel] = mapped.pop(snake)
            if "animal_tags" in mapped and "tagNo" not in mapped:
                tags = mapped.pop("animal_tags")
                mapped["tagNo"] = ",".join(tags) if isinstance(tags, list) else tags
            obj = mapped
        return super().model_validate(obj, **kwargs)


class FarmerSummary(BaseModel):
    """Lightweight farmer summary safe to embed in a JWT payload."""

    farmerName: Optional[str] = None
    societyName: Optional[str] = None
    farmerCode: Optional[str] = None
    totalAnimals: Optional[int] = None
    recordCount: int = 0


class FarmerDataEnvelope(BaseModel):
    """Cache envelope around raw farmer transport records.

    ``FarmerModel`` and ``FarmerRecord`` describe different boundaries. The
    former is normalized for domain use; this envelope preserves the camelCase
    cache/API representation. ``from_records`` is the explicit bridge between
    them.
    """

    farmers: List[FarmerRecord] = []
    aiTechnicians: List[dict] = []
    fetchedAt: Optional[str] = None
    # When the AI technician list was last fetched (or last tried, when the
    # lookup failed), so the agent can say how old the list is and when a
    # failed lookup last ran. Records cached before this field existed have
    # no value; readers fall back to fetchedAt, stamped just before the
    # technician fetch in the same refresh.
    aiTechniciansFetchedAt: Optional[str] = None
    source: Optional[str] = None
    stale: bool = False
    staleReason: Optional[str] = None
    refreshAfter: Optional[str] = None
    lookupStatus: Optional[str] = None
    # When every per-animal record was last fetched, even if none came back, so
    # tags with no data are not refetched on every voice turn. Refreshes carry
    # it over with the animals until the refresh interval has passed.
    animalsFetchedAt: Optional[str] = None
    # Tags whose animal fetch failed on the last refresh (they keep what was
    # cached), so animalsFetchedAt is not read as "every record is current".
    animalsFailedTags: List[str] = []

    @classmethod
    def from_records(
        cls,
        records: list,
        source: str = "api",
        lookup_status: str = "found",
    ) -> "FarmerDataEnvelope":
        """Create an envelope from raw dictionaries or Pydantic models."""
        farmers = [
            FarmerRecord.model_validate(
                record if isinstance(record, dict) else record.model_dump()
            )
            for record in records
        ]
        return cls(
            farmers=farmers,
            fetchedAt=datetime.now(timezone.utc).isoformat(),
            source=source,
            lookupStatus=lookup_status,
        )

    @classmethod
    def not_found(cls, source: str = "api") -> "FarmerDataEnvelope":
        """Return an empty envelope tagged as a confirmed upstream miss."""
        return cls(
            farmers=[],
            fetchedAt=datetime.now(timezone.utc).isoformat(),
            source=source,
            lookupStatus="not_found",
        )

    @classmethod
    def unknown(cls, source: str = "api") -> "FarmerDataEnvelope":
        """Return an empty envelope for ambiguous/failed upstream lookups."""
        return cls(
            farmers=[],
            fetchedAt=datetime.now(timezone.utc).isoformat(),
            source=source,
            lookupStatus="unknown",
        )

    def to_summary(self) -> FarmerSummary:
        """Extract the first farmer's lightweight JWT summary."""
        first = self.farmers[0] if self.farmers else None
        return FarmerSummary(
            farmerName=first.farmerName if first else None,
            societyName=first.societyName if first else None,
            farmerCode=first.farmerCode if first else None,
            totalAnimals=first.totalAnimals if first else None,
            recordCount=len(self.farmers),
        )
