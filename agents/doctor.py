from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.settings import ModelSettings

from agents.deps import FarmerContext
from agents.tools.doctor_search import doctor_search_documents
from agents.tools.telemetry import reporting
from helpers.utils import get_prompt, get_today_date_str
from app.config import get_config_value, settings


def _doctor_max_output_tokens() -> int:
    """The doctor persona's own output limit. It shares the agent's tiers, so a
    tier's max_output_tokens applies to it too, never above this."""
    override = str(get_config_value("DOCTOR_MAX_TOKENS", ""))
    if override.isdigit():
        return int(override)
    return 1200


DOCTOR_MAX_OUTPUT_TOKENS = _doctor_max_output_tokens()


def _doctor_request_limit() -> int:
    """Allow enough model turns for treatment completeness searches plus synthesis."""
    override = str(get_config_value("DOCTOR_REQUEST_LIMIT", ""))
    if override.isdigit() and int(override) > 0:
        return int(override)
    return 10


# Clinical answers may retrieve evidence, but cannot invoke farmer-service,
# booking, financial, milk-collection, or network tools.
DOCTOR_TOOLS = [
    Tool(
        reporting(doctor_search_documents),
        name="search_documents",
        takes_ctx=False,
        docstring_format="auto",
        require_parameter_descriptions=True,
    )
]


doctor_agent = Agent(
    model=None,
    name="Amul Doctor Agent",
    instrument=True,
    output_type=str,
    deps_type=FarmerContext,
    retries=5,
    tools=DOCTOR_TOOLS,
    end_strategy="exhaustive",
    model_settings=ModelSettings(
        max_tokens=DOCTOR_MAX_OUTPUT_TOKENS,
        parallel_tool_calls=False,
        request_limit=_doctor_request_limit(),
    ),
)


@doctor_agent.instructions
def get_doctor_instructions(ctx: RunContext) -> str:
    return get_prompt(
        "doctor_system_translation_pipeline.md",
        context={"today_date": get_today_date_str()},
    )
