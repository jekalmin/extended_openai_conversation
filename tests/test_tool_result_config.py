"""Per-agent pagination controls and persisted selector-value regression tests."""

from unittest.mock import MagicMock

import pytest

from custom_components.extended_openai_conversation.config_flow import (
    ExtendedOpenAIAITaskSubentryFlowHandler,
    ExtendedOpenAISubentryFlowHandler,
    _advanced_form_values,
    _validate_tool_result_pagination_input,
)
from custom_components.extended_openai_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_CONTEXT_TRUNCATE_STRATEGY,
    CONF_TOOL_RESULT_PAGE_TOKENS,
    CONF_TOOL_RESULT_PAGINATION,
    CONF_TOOL_RESULT_TTL_TIME,
    CONF_TOOL_RESULT_TTL_TURNS,
)


@pytest.mark.parametrize(
    "handler_type",
    [ExtendedOpenAISubentryFlowHandler, ExtendedOpenAIAITaskSubentryFlowHandler],
)
async def test_tool_pagination_settings_exist_without_other_compaction(
    hass, handler_type
):
    handler = handler_type()
    handler.hass = hass
    handler.context = {"source": "reconfigure"}
    handler.options = {CONF_TOOL_RESULT_TTL_TURNS: 3}
    handler._temp_data = {
        CONF_CHAT_MODEL: "gpt-4o-mini",
        CONF_CONTEXT_TRUNCATE_STRATEGY: [],
    }
    entry = MagicMock(data={})
    handler._get_entry = MagicMock(return_value=entry)
    handler.async_show_form = MagicMock(return_value={"type": "form"})
    await handler.async_step_advanced()
    schema = handler.async_show_form.call_args.kwargs["data_schema"].schema
    fields = {key.schema: key for key in schema}
    assert {
        CONF_TOOL_RESULT_PAGINATION,
        CONF_TOOL_RESULT_PAGE_TOKENS,
        CONF_TOOL_RESULT_TTL_TURNS,
        CONF_TOOL_RESULT_TTL_TIME,
    } <= fields.keys()
    assert fields[CONF_TOOL_RESULT_TTL_TURNS].description["suggested_value"] == "3"
    assert "max" not in schema[fields[CONF_TOOL_RESULT_PAGE_TOKENS]].config


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (CONF_TOOL_RESULT_PAGE_TOKENS, 0),
        (CONF_TOOL_RESULT_PAGE_TOKENS, True),
        (CONF_TOOL_RESULT_PAGE_TOKENS, 1.5),
        (CONF_TOOL_RESULT_TTL_TURNS, "0"),
        (CONF_TOOL_RESULT_TTL_TURNS, "-1"),
        (CONF_TOOL_RESULT_TTL_TIME, "0h"),
        (CONF_TOOL_RESULT_TTL_TIME, "2w"),
    ],
)
def test_invalid_tool_pagination_settings_are_field_errors(field, value):
    assert field in _validate_tool_result_pagination_input({field: value})


@pytest.mark.parametrize("turns", ["", "3", 3])
def test_tool_snapshot_lifetimes_normalize_without_str_int_save_bug(turns):
    values = _advanced_form_values({CONF_TOOL_RESULT_TTL_TURNS: turns}, None)
    assert isinstance(values[CONF_TOOL_RESULT_TTL_TURNS], str)
    values[CONF_TOOL_RESULT_TTL_TIME] = "10m"
    values[CONF_TOOL_RESULT_PAGE_TOKENS] = 1000000
    assert not _validate_tool_result_pagination_input(values)
    assert values[CONF_TOOL_RESULT_TTL_TURNS] == (None if turns == "" else 3)
    assert values[CONF_TOOL_RESULT_TTL_TIME] == "10m"
