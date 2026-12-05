"""Tools for the Sunbird VA API. Each is wrapped in ``reporting`` so its TOOL step
says how the call went (agents/tools/telemetry.py)."""
from pydantic_ai import Tool

from agents.tools.telemetry import reporting
from agents.tools.fodderinfo import FODDER_TOOLS, prepare_fodder_tool
from agents.tools.listings import request_cattle_listings, request_fodder_listings, prepare_fodder_request, prepare_legacy_fodder

from agents.tools.ai_call import create_ai_call, prepare_create_ai_call, request_ai_booking, prepare_interactive_booking
from agents.tools.milk_collection import (
    get_farmer_milk_collection_details,
    prepare_get_farmer_milk_collection_details,
    request_milk_records,
    read_displayed_milk_records,
    prepare_interactive_milk,
)
from agents.tools.bonus import (
    get_farmer_bonus_amount,
    prepare_get_farmer_bonus_amount,
)
from agents.tools.cattle_trade import (
    get_cattle_trade_prices,
    get_verified_cattle_listings,
)
from agents.tools.farmer_profile import refresh_farmer_profile, prepare_refresh_farmer_profile
from agents.tools.herd import find_animals, prepare_find_animals
from agents.tools.search import search_documents
from agents.tools.vet_offices import find_nearby_vet_offices
from agents.tools.union_schemes import get_union_scheme_data, prepare_get_union_scheme_data
from agents.tools.loan import check_loan_eligibility, prepare_check_loan_eligibility
from agents.tools.vistaar import (
    request_mandi_prices, request_scheme_info, prepare_selector_tool, prepare_text_selector_tool,
    get_vistaar_weather,
    get_vistaar_mandi_prices,
    get_vistaar_scheme_info,
)
from agents.tools.vistaar_shc import (
    get_vistaar_soil_health_card,
    prepare_get_vistaar_soil_health_card,
)
from agents.tools.memory_tools import (
    list_memories,
    prepare_memory_tool,
    read_memory,
    search_memories,
)
from agents.tools.vistaar_pmkisan import (
    check_pm_kisan_status_with_otp,
    initiate_pm_kisan_status_check,
    prepare_pm_kisan_tool,
)

TOOLS = [
    Tool(reporting(request_cattle_listings), prepare=prepare_selector_tool),
    Tool(reporting(request_fodder_listings), prepare=prepare_fodder_request),
    Tool(reporting(request_mandi_prices), prepare=prepare_selector_tool),
    Tool(reporting(request_scheme_info), prepare=prepare_selector_tool),
    Tool(reporting(request_ai_booking), prepare=prepare_interactive_booking),
    Tool(reporting(request_milk_records), prepare=prepare_interactive_milk),
    Tool(reporting(read_displayed_milk_records), prepare=prepare_interactive_milk),
    *(Tool(reporting(tool), prepare=prepare_fodder_tool if tool.__name__ == "lookup_fodder_locations" else prepare_legacy_fodder)
      for tool in FODDER_TOOLS),
    # # Search Terms

    # Search Documents
    Tool(
        reporting(search_documents),
        takes_ctx=False, # No context is needed for this tool
        docstring_format='auto',
        require_parameter_descriptions=True,
    ),

    Tool(
        search_memories,
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_memory_tool,
    ),
    Tool(
        list_memories,
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_memory_tool,
    ),
    Tool(
        read_memory,
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_memory_tool,
    ),

    # Available to anonymous callers too: a profile location helps, but the tool
    # can ask for a taluka or village when no unambiguous profile is available.
    Tool(
        reporting(find_nearby_vet_offices),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
    ),

    Tool(
        reporting(create_ai_call),
        takes_ctx=True,  # needs ctx.deps.ensure_in_scope for moderation gating
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_create_ai_call,  # hidden unless a farmer record was resolved
    ),

    Tool(
        reporting(get_farmer_milk_collection_details),
        takes_ctx=True,  # identity and account codes come only from signed-in deps
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_get_farmer_milk_collection_details,  # hide unless a farmer is resolved
    ),

    Tool(
        reporting(get_farmer_bonus_amount),
        takes_ctx=True,  # identity and account codes come only from signed-in deps
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_get_farmer_bonus_amount,  # hide unless a farmer is resolved
    ),

    Tool(
        reporting(get_cattle_trade_prices),
        takes_ctx=False,
        docstring_format='auto',
        require_parameter_descriptions=True,
    ),

    Tool(
        reporting(get_verified_cattle_listings),
        prepare=prepare_text_selector_tool,
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
    ),

    Tool(
        reporting(get_union_scheme_data),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=False,
        prepare=prepare_get_union_scheme_data,
    ),

    # The farmer's own animals: lookup by name, tag or description, with how
    # complete and current the records are (agents/tools/herd.py). Shared with voice.
    Tool(
        reporting(find_animals),
        takes_ctx=True,  # keyed by the signed-in mobile only
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_find_animals,  # hidden unless a farmer record was resolved
    ),

    # The farmer record and AI technician list with their ages and a bounded
    # refresh (agents/tools/farmer_profile.py). Shared with voice.
    Tool(
        reporting(refresh_farmer_profile),
        takes_ctx=True,  # keyed by the signed-in mobile only
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_refresh_farmer_profile,  # hidden unless a farmer record was resolved
    ),

    Tool(
        reporting(check_loan_eligibility),
        takes_ctx=True,
        docstring_format='auto',
        prepare=prepare_check_loan_eligibility,  # hidden unless feature on + caller phone resolved
    ),


    # # Get Animal by Tag (temporarily disabled)

    # # Get CVCC Health Details (temporarily disabled)

    # # Get Farmer by Mobile Number (temporarily disabled)

    # # Search Videos

    # # Reverse Geocode - Do we need this?

    # # Weather Forecast

    # # Weather Historical

    # # Mandi Prices

    # # Agricultural Services (KVK, CHC, etc.)

    # # Geocode

    # # Agristack
    # # Scheme Codes

    # # Scheme Info (single scheme)

    # # Multiple Schemes Info (with automatic state-first prioritization)

    # # MahaDBT

    # # Agricultural Staff Contact

]

# Bharat Vistaar discovery is Beckn-native. SHC retains its narrower prepare
# gate because it returns a private rich artifact.
TOOLS.extend([
    Tool(
        reporting(get_vistaar_weather),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
    ),
    Tool(
        reporting(get_vistaar_mandi_prices),
        prepare=prepare_text_selector_tool,
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
    ),
    Tool(
        reporting(get_vistaar_scheme_info),
        prepare=prepare_text_selector_tool,
        takes_ctx=False,
        docstring_format='auto',
        require_parameter_descriptions=True,
    ),
    Tool(
        reporting(get_vistaar_soil_health_card),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_get_vistaar_soil_health_card,
    ),
    Tool(
        reporting(initiate_pm_kisan_status_check),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_pm_kisan_tool,
    ),
    Tool(
        reporting(check_pm_kisan_status_with_otp),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_pm_kisan_tool,
    ),
])

# ── Voice agent tool registries (Inc 7.2) ────────────────────────────────────
# The voice agent uses its own tool set, kept SEPARATE from chat's TOOLS above
# (Option A). They legitimately differ per surface: a "working on it" nudge
# wrapper for telephony latency, different takes_ctx flags, and voice-only tools.
# Per the tool-by-tool reconciliation:
#   - search_documents uses the unified no-ctx fn (voice's ctx was unused)
#   - the milk-collection AND union-scheme prepare-guards are applied to voice too
#   - get_union_scheme_data stays signed-in-only
#   - the profile/herd/tags tools stay disabled (redundant with runtime context)
