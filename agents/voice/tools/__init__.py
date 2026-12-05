"""
Tools for the Sunbird VA API.
"""
import functools
import inspect

from pydantic_ai import Tool
from agents.voice.tools.milk_collection import get_farmer_milk_collection_details
from agents.voice.tools.terms import search_terms
from agents.voice.tools.search import search_documents
from agents.voice.tools.vet_offices import find_nearby_vet_offices
from agents.voice.tools.ai_call import create_ai_call
from agents.voice.tools.conversation_state import signal_conversation_state
from agents.voice.tools.farmer_cached import get_farmer_profile, get_herd_summary, list_animal_tags
from agents.voice.tools.common import fire_tool_call_nudge
from agents.voice.tools.union_schemes import get_union_scheme_data, prepare_get_union_scheme_data
from agents.voice.tools.loan import check_loan_eligibility, prepare_check_loan_eligibility
from agents.voice.tools.bonus import get_farmer_bonus_amount, prepare_get_farmer_bonus_amount
from agents.voice.services.farmer_identity import prepare_requires_farmer_identity
from agents.tools.cattle_trade import (
    get_cattle_trade_prices,
    get_verified_cattle_listings,
)
from agents.tools.fodderinfo import FODDER_TOOLS, prepare_fodder_tool
from agents.tools.memory_tools import (
    list_memories,
    prepare_memory_tool,
    read_memory,
    search_memories,
)
from agents.tools.vistaar import get_vistaar_mandi_prices
from agents.voice.tools.vistaar import get_vistaar_weather
from agents.tools.telemetry import reporting
from agents.tools.farmer_profile import refresh_farmer_profile_spoken, prepare_refresh_farmer_profile
from agents.tools.herd import find_animals_spoken, prepare_find_animals


def _with_nudge_signal(func):
    """Wrap a tool function so it fires the nudge event on invocation, and tells
    its TOOL span how the call went (agents/tools/telemetry.py)."""
    func = reporting(func)
    if inspect.iscoroutinefunction(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            fire_tool_call_nudge()
            return await func(*args, **kwargs)
        return wrapper
    else:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            fire_tool_call_nudge()
            return func(*args, **kwargs)
        return wrapper


BASE_TOOLS = [
    *(Tool(_with_nudge_signal(tool), prepare=prepare_fodder_tool) for tool in FODDER_TOOLS),
    Tool(
        _with_nudge_signal(search_terms),
        takes_ctx=False,
    ),
    Tool(
        _with_nudge_signal(search_documents),
        takes_ctx=True,
    ),
    # The identity-taking tools. `prepare` withholds each one on a turn
    # whose farmer identity is unresolved: with no farmer block to copy codes
    # from, the model invented them (`MISSING`, `F12345`, farmer names in
    # `farmerCode`) rather than stopping. Telling it not to is already in the
    # prompt and is what the measured 10-20% failure rate ignores — the tool has
    # to be absent, not discouraged. See issue #282.
    Tool(
        _with_nudge_signal(create_ai_call),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_requires_farmer_identity,
    ),
    Tool(
        _with_nudge_signal(get_farmer_milk_collection_details),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_requires_farmer_identity,
    ),
    Tool(
        _with_nudge_signal(get_cattle_trade_prices),
        takes_ctx=False,
        docstring_format='auto',
        require_parameter_descriptions=True,
    ),
    Tool(
        _with_nudge_signal(get_verified_cattle_listings),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
    ),
    Tool(
        _with_nudge_signal(get_vistaar_mandi_prices),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
    ),
    # AMUL-81. Like mandi, not identity-gated: with no farmer district the
    # forecast falls back to Anand and says so.
    Tool(
        _with_nudge_signal(get_vistaar_weather),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
    ),
    Tool(
        reporting(signal_conversation_state),
        takes_ctx=True,
        docstring_format='auto',
    ),
    # Not identity-gated: the lookup takes no farmer codes, and a caller whose
    # record never resolved can still be placed by the taluka they say out loud.
    Tool(
        _with_nudge_signal(find_nearby_vet_offices),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
    ),
    Tool(
        _with_nudge_signal(check_loan_eligibility),
        takes_ctx=True,
        docstring_format='auto',
        prepare=prepare_check_loan_eligibility,  # hidden unless feature on + caller phone resolved
    ),
]

SIGNED_IN_FARMER_TOOLS = [
    Tool(
        _with_nudge_signal(search_memories),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_memory_tool,
    ),
    Tool(
        _with_nudge_signal(list_memories),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_memory_tool,
    ),
    Tool(
        _with_nudge_signal(read_memory),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_memory_tool,
    ),

    # # Get Farmer Profile (disabled — redundant with _build_compact_farmer_summary
    # # context; the brittle farmers[0]-only read returned "not available" when
    # # the cached record was missing fields, while context already had them).
    # Tool(
    #     _with_nudge_signal(get_farmer_profile),
    #     takes_ctx=True,
    #     docstring_format='auto',
    #     require_parameter_descriptions=False,
    # ),

    # # Get Herd Summary (disabled — same cache as context; root of the Turn-A
    # # "I don't have your herd info" failure. Counts now always surfaced in
    # # the runtime context with len(tags) fallback, matching chat's pattern).
    # Tool(
    #     _with_nudge_signal(get_herd_summary),
    #     takes_ctx=True,
    #     docstring_format='auto',
    #     require_parameter_descriptions=False,
    # ),

    # # List Animal Tags (disabled — runtime context now lists all tags inline
    # # (no truncation), so a tool round-trip is no longer needed).
    # Tool(
    #     _with_nudge_signal(list_animal_tags),
    #     takes_ctx=True,
    #     docstring_format='auto',
    #     require_parameter_descriptions=False,
    # ),

    # The farmer's own animals, shared with chat (agents/tools/herd.py): tags come
    # back as their last four digits in words, as the call's context names them.
    Tool(
        _with_nudge_signal(find_animals_spoken),  # named find_animals, like chat's
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_find_animals,
    ),
    # The farmer record and AI technicians with their ages and a bounded
    # refresh, shared with chat (agents/tools/farmer_profile.py).
    Tool(
        _with_nudge_signal(refresh_farmer_profile_spoken),  # named refresh_farmer_profile, like chat's
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=True,
        prepare=prepare_refresh_farmer_profile,
    ),
    Tool(
        _with_nudge_signal(get_union_scheme_data),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=False,
        prepare=prepare_get_union_scheme_data,
    ),
    Tool(
        _with_nudge_signal(get_farmer_bonus_amount),
        takes_ctx=True,
        docstring_format='auto',
        require_parameter_descriptions=False,
        prepare=prepare_get_farmer_bonus_amount,
    ),
]

TOOLS = BASE_TOOLS
