"""Every function type, executed by a real Home Assistant.

A test fails when a Home Assistant change breaks a function, which the mocked
unit tests cannot notice.
"""

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from pytest_homeassistant.common import async_mock_service
import yaml

from homeassistant.components.recorder import get_instance
from homeassistant.components.recorder.statistics import async_add_external_statistics
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import intent
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util

FIXTURES = Path(__file__).parent.parent / "fixtures" / "functions"


def fixture_tool(file: str, name: str) -> dict[str, Any]:
    """Load one function tool from the example fixtures."""
    tools = yaml.safe_load((FIXTURES / f"{file}_example.yaml").read_text())
    return next(tool for tool in tools if tool["spec"]["name"] == name)


def tool(tool_name: str, /, **function: Any) -> dict[str, Any]:
    """Build a function tool without parameters."""
    return {
        "spec": {
            "name": tool_name,
            "description": tool_name,
            "parameters": {"type": "object", "properties": {}},
        },
        "function": function,
    }


@pytest.fixture
async def lamp(ha: HomeAssistant) -> str:
    """A real, switchable entity."""
    assert await async_setup_component(
        ha, "input_boolean", {"input_boolean": {"lamp": None}}
    )
    return "input_boolean.lamp"


async def run(
    setup_agent, model, tool_config, arguments=None, *, expose=(), context=None
) -> str:
    """Let the model call one tool and return what it gets back."""
    ask = await setup_agent([tool_config], expose=expose)
    model.call_tool(tool_config["spec"]["name"], arguments or {})
    model.say("Done")

    result = await ask(context=context)

    assert result.response.response_type != intent.IntentResponseType.ERROR, (
        result.response.speech
    )
    assert result.response.speech["plain"]["speech"] == "Done"
    return model.tool_result()


async def test_default_execute_services(ha, setup_agent, model, lamp) -> None:
    """The default tool set switches a real entity."""
    ask = await setup_agent(expose=(lamp,))
    model.call_tool(
        "execute_services",
        {
            "list": [
                {
                    "domain": "input_boolean",
                    "service": "turn_on",
                    "service_data": {"entity_id": [lamp]},
                }
            ]
        },
    )
    model.say("Done")

    await ask("Turn on the lamp")

    assert ha.states.get(lamp).state == "on"
    assert "True" in model.tool_result()
    assert lamp in model.requests[0]["messages"][0]["content"]


async def test_default_get_attributes(setup_agent, model, lamp) -> None:
    """The default attribute tool renders state attributes."""
    ask = await setup_agent(expose=(lamp,))
    model.call_tool("get_attributes", {"entity_id": [lamp]})
    model.say("Done")

    await ask()

    assert "'editable': False" in model.tool_result()


async def test_default_tools_survive_a_second_message(setup_agent, model) -> None:
    """An agent without configured functions keeps working."""
    ask = await setup_agent()
    model.say("One")
    model.say("Two")

    await ask()
    result = await ask()

    assert result.response.speech["plain"]["speech"] == "Two"


async def test_service_on_unexposed_entity_is_refused(
    ha, setup_agent, model, lamp
) -> None:
    """A tool call cannot reach an entity that is not exposed."""
    ask = await setup_agent(
        [fixture_tool("native_execute_service", "execute_services")]
    )
    ha.states.async_set("input_boolean.other", "off")
    model.call_tool(
        "execute_services",
        {
            "list": [
                {
                    "domain": "input_boolean",
                    "service": "turn_on",
                    "service_data": {"entity_id": ["input_boolean.other"]},
                }
            ]
        },
    )

    result = await ask()

    assert result.response.response_type == intent.IntentResponseType.ERROR
    assert ha.states.get("input_boolean.other").state == "off"


async def test_color_temp_becomes_kelvin(ha, setup_agent, model) -> None:
    """Models still send color_temp, which light services no longer accept."""
    calls = async_mock_service(ha, "light", "turn_on")
    ha.states.async_set("light.desk", "off")

    await run(
        setup_agent,
        model,
        fixture_tool("native_execute_service", "execute_services"),
        {
            "list": [
                {
                    "domain": "light",
                    "service": "turn_on",
                    "service_data": {"entity_id": ["light.desk"], "color_temp": 250},
                }
            ]
        },
        expose=("light.desk",),
    )

    assert calls[0].data["color_temp_kelvin"] == 4000
    assert "color_temp" not in calls[0].data


async def test_delayed_service_runs_later(ha, setup_agent, model, lamp) -> None:
    """A delay argument schedules the call."""
    result = await run(
        setup_agent,
        model,
        fixture_tool("native_execute_service", "execute_services"),
        {
            "delay": {"seconds": 0},
            "list": [
                {
                    "domain": "input_boolean",
                    "service": "turn_on",
                    "service_data": {"entity_id": [lamp]},
                }
            ],
        },
        expose=(lamp,),
    )

    await ha.async_block_till_done(wait_background_tasks=True)
    assert result == "Scheduled"
    assert ha.states.get(lamp).state == "on"


# The recorder session is used from two threads, which the in-memory database
# of the test harness does not allow. A file database behaves like production.
@pytest.mark.parametrize("persistent_database", [True])
async def test_get_history(ha, setup_agent, model, lamp) -> None:
    """History comes from the real recorder."""
    await ha.services.async_call(
        "input_boolean", "turn_on", {"entity_id": lamp}, blocking=True
    )
    await ha.async_block_till_done()
    await get_instance(ha).async_block_till_done()

    result = await run(
        setup_agent,
        model,
        fixture_tool("native_get_history", "get_history"),
        {"entity_ids": [lamp]},
        expose=(lamp,),
    )

    assert lamp in result
    assert "'state': 'on'" in result


async def test_get_statistics(ha, setup_agent, model) -> None:
    """Statistics come from the real recorder."""
    start = dt_util.utcnow().replace(minute=0, second=0, microsecond=0) - timedelta(
        days=1
    )
    async_add_external_statistics(
        ha,
        {
            "has_sum": True,
            "mean_type": 0,
            "name": "Energy",
            "source": "test",
            "statistic_id": "test:energy",
            "unit_class": "energy",
            "unit_of_measurement": "kWh",
        },
        [
            {"start": start, "sum": 1.0},
            {"start": start + timedelta(hours=1), "sum": 3.0},
        ],
    )
    await get_instance(ha).async_block_till_done()

    result = await run(
        setup_agent,
        model,
        fixture_tool("native_get_statistics", "get_statistics"),
        {
            "start_time": (start - timedelta(days=1)).isoformat(),
            "end_time": dt_util.utcnow().isoformat(),
            "statistic_ids": ["test:energy"],
            "period": "day",
        },
    )

    assert "test:energy" in result
    assert "'change'" in result


async def test_get_energy(ha, setup_agent, model) -> None:
    """Energy preferences are readable."""
    result = await run(
        setup_agent, model, tool("get_energy", type="native", name="get_energy")
    )

    assert result == "{}"


async def test_add_automation(ha, setup_agent, model, tmp_path, lamp) -> None:
    """An automation is validated, written and loaded."""
    (tmp_path / "automations.yaml").write_text("[]")
    (tmp_path / "configuration.yaml").write_text(
        "automation: !include automations.yaml\n"
    )
    assert await async_setup_component(ha, "automation", {"automation": []})
    automation = {
        "alias": "Lamp at noon",
        "triggers": [{"trigger": "time", "at": "12:00:00"}],
        "actions": [{"action": "input_boolean.turn_on", "target": {"entity_id": lamp}}],
    }

    result = await run(
        setup_agent,
        model,
        tool("add_automation", type="native", name="add_automation"),
        {"automation_config": yaml.safe_dump(automation)},
    )

    assert result == "Success"
    assert ha.states.get("automation.lamp_at_noon").state == "on"
    # Cancel its time trigger before the test harness looks for leftovers.
    await ha.services.async_call(
        "automation",
        "turn_off",
        {"entity_id": "automation.lamp_at_noon"},
        blocking=True,
    )


async def test_get_user(ha, setup_agent, model, hass_admin_user) -> None:
    """The caller's name is resolved from the conversation context."""
    result = await run(
        setup_agent,
        model,
        tool("get_user", type="native", name="get_user_from_user_id"),
        context=Context(user_id=hass_admin_user.id),
    )

    assert hass_admin_user.name in result


async def test_script(ha, setup_agent, model, lamp) -> None:
    """A script sequence runs with the arguments as variables."""
    await run(
        setup_agent,
        model,
        tool(
            "light_up",
            type="script",
            sequence=[
                {
                    "action": "input_boolean.turn_on",
                    "target": {"entity_id": "{{ target }}"},
                }
            ],
        ),
        {"target": lamp},
    )

    assert ha.states.get(lamp).state == "on"


async def test_template(ha, setup_agent, model) -> None:
    """A template renders live states."""
    ha.states.async_set("sensor.temperature", "21")

    result = await run(
        setup_agent,
        model,
        tool(
            "read",
            type="template",
            value_template="{{ states('sensor.temperature') }} {{ unit }}",
        ),
        {"unit": "C"},
    )

    assert result == "21 C"


async def test_composite(ha, setup_agent, model) -> None:
    """Each step of a composite sees the earlier responses."""
    ha.states.async_set("sensor.office_temperature", "20")
    ha.states.async_set("sensor.office_humidity", "40")
    ha.states.async_set("light.office", "on")

    result = await run(
        setup_agent,
        model,
        fixture_tool("composite", "get_room_status"),
        {"room_name": "office"},
    )

    assert "Temperature: 20" in result
    assert "Humidity: 40" in result
    assert "Light: on" in result


async def test_rest(ha, setup_agent, model, aioclient_mock) -> None:
    """A REST call renders its URL and value template."""
    aioclient_mock.get("http://example.test/weather?city=Seoul", json={"temp": 7})

    result = await run(
        setup_agent,
        model,
        tool(
            "weather",
            type="rest",
            resource_template="http://example.test/weather?city={{ city }}",
            value_template="{{ value_json.temp }} degrees",
        ),
        {"city": "Seoul"},
    )

    assert result == "7 degrees"


async def test_scrape(ha, setup_agent, model, aioclient_mock) -> None:
    """HTML is fetched and scraped."""
    aioclient_mock.get(
        "http://example.test/news",
        text='<html><span class="titleline"><a href="/a">First</a></span></html>',
    )

    result = await run(
        setup_agent,
        model,
        tool(
            "news",
            type="scrape",
            resource="http://example.test/news",
            sensor=[{"name": "headline", "select": ".titleline > a"}],
        ),
    )

    assert result == "First"


async def test_sqlite(ha, setup_agent, model, temp_db_path) -> None:
    """A query runs against a database."""
    result = await run(
        setup_agent,
        model,
        tool(
            "query",
            type="sqlite",
            db_url=f"file:{temp_db_path}",
            query="SELECT state FROM states WHERE entity_id = '{{ entity_id }}'",
            single=True,
        ),
        {"entity_id": "sensor.temperature"},
    )

    assert "22.5" in result


async def test_bash(ha, setup_agent, model) -> None:
    """A shell command runs in the workspace."""
    result = await run(
        setup_agent, model, fixture_tool("bash", "print_working_directory")
    )

    assert "'exit_code': 0" in result
    assert "extended_openai_conversation" in result


async def test_write_edit_read_file(ha, setup_agent, model, tmp_path) -> None:
    """A file can be written, edited and read back."""
    tools = [
        fixture_tool("write_file", "write_relative_path"),
        tool("edit", type="edit_file", path="note.txt", old_text="old", new_text="new"),
        tool("read", type="read_file", path="note.txt"),
    ]
    ask = await setup_agent(tools)
    model.call_tool(
        "write_relative_path", {"filename": "note.txt", "content": "old text"}
    )
    model.call_tool("edit", {})
    model.call_tool("read", {})
    model.say("Done")

    await ask()

    assert "new text" in model.tool_result()
    assert (
        tmp_path / "extended_openai_conversation" / "note.txt"
    ).read_text() == "new text"
