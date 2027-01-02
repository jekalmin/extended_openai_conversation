"""Does a real model, through the integration, do what the user asked?

Graded by the states of the home, never by the wording of the reply.
"""

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from custom_components.extended_openai_conversation.const import (
    DEFAULT_CONF_FUNCTION_TOOLS,
)
from homeassistant.helpers import intent

from .conftest import MODEL, RESULTS, RUNS

SCENARIOS = yaml.safe_load(Path(__file__).with_name("scenarios.yaml").read_text())


@pytest.mark.parametrize("run", range(RUNS))
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda scenario: scenario["id"])
async def test_scenario(ha, setup_agent, devices, record, scenario, run) -> None:
    """The states under `expect` change and nothing else does."""
    for entity_id, value in scenario.get("given", {}).items():
        domain = entity_id.split(".")[0]
        assert domain == "input_boolean", "`given` only switches booleans"
        await ha.services.async_call(
            domain, f"turn_{value}", {"entity_id": entity_id}, blocking=True
        )
    before = {entity_id: ha.states.get(entity_id).state for entity_id in devices}

    tools = deepcopy(DEFAULT_CONF_FUNCTION_TOOLS) + scenario.get("extra_functions", [])
    ask = await setup_agent(tools, expose=tuple(devices), chat_model=MODEL)

    passed = False
    try:
        result = await ask(scenario["say"])
        after = {entity_id: ha.states.get(entity_id).state for entity_id in devices}
        assert result.response.response_type != intent.IntentResponseType.ERROR, (
            result.response.speech
        )
        assert after == before | scenario["expect"], (
            f"states: {after}, tool calls: {record.tool_calls},"
            f" reply: {result.response.speech['plain']['speech']}"
        )
        passed = True
    finally:
        RESULTS.append((scenario["id"], passed, record))
