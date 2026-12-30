"""Regression coverage for oversized results, scope isolation, and snapshot TTLs."""

from datetime import UTC, datetime, timedelta
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.extended_openai_conversation.const import (
    BROWSE_TOOL_RESULT_FUNCTION_NAME,
    CONF_CONTEXT_THRESHOLD,
    CONF_MAX_TOKENS,
    CONF_TOOL_RESULT_PAGE_TOKENS,
    CONF_TOOL_RESULT_PAGINATION,
    INTERNAL_FUNCTION_NAMES,
)
from custom_components.extended_openai_conversation.context_management.compaction import (
    _estimate_serialized_tokens,
)
from custom_components.extended_openai_conversation.context_management.recall_snapshot import (
    RecallSnapshotScope,
    RecallSnapshotStore,
)
from custom_components.extended_openai_conversation.context_management.tool_result import (
    paginate_tool_messages,
    snapshot_tool_result,
)
from custom_components.extended_openai_conversation.entity import (
    ExtendedOpenAIBaseLLMEntity,
    MCPAgentContext,
    _make_tool_result_content,
    _tool_result_data,
)
from custom_components.extended_openai_conversation.functions.tool_result import (
    BrowseToolResultFunction,
    build_browse_tool_result_function_tool,
)
from custom_components.extended_openai_conversation.runtime import OpenAIServiceRuntime
from homeassistant.components import conversation


def test_tool_pages_preserve_complete_json_and_respect_page_budget():
    """Even a single huge, escaped Unicode value is available without truncation."""
    store = RecallSnapshotStore()
    scope = RecallSnapshotScope("agent", "conversation")
    text = json.dumps({"result": {"value": '\\λ🙂"' * 3000}}, ensure_ascii=False)
    result = snapshot_tool_result(text, store, scope, 400, 3, timedelta(hours=2))
    fragments = []
    for number in range(1, result["total_pages"] + 1):
        page = store.browse(scope, result["snapshot_id"], number)
        from custom_components.extended_openai_conversation.context_management.tool_result import (
            tool_result_page,
        )

        payload = tool_result_page(result["snapshot_id"], page)
        assert _estimate_serialized_tokens({"result": payload}) <= 400
        assert payload["current_page"] == number
        fragments.append(payload["content"])
    assert "".join(fragments) == text
    assert result["ttl_turns_remaining"] == 3
    assert result["ttl_seconds_remaining"] == 7200
    assert datetime.fromisoformat(result["expires_at"]).tzinfo is not None


def test_tool_pagination_prevents_oversized_active_turn_and_releases_old_pages():
    """Latest tool data fits without retaining prior page contents in context."""
    store = RecallSnapshotStore()
    scope = RecallSnapshotScope("agent", "conversation")
    messages = [
        {"role": "system", "content": "You are a helpful agent."},
        {"role": "user", "content": "Read the report."},
        {
            "role": "tool",
            "tool_call_id": "old",
            "content": json.dumps({"result": "old" * 20000}),
        },
        {
            "role": "tool",
            "tool_call_id": "new",
            "content": json.dumps({"result": "new" * 20000}),
        },
    ]
    replacements = paginate_tool_messages(
        messages, [], store, scope, 1000, 3000, 3, timedelta(hours=2)
    )
    assert "content" not in replacements["old"]["result"]
    assert replacements["new"]["result"]["content"]
    assert _estimate_serialized_tokens({"messages": messages, "tools": []}) <= 3000
    # Rebuilding a request does not create another snapshot or refresh its TTL.
    rebuilt = paginate_tool_messages(
        messages, [], store, scope, 1000, 3000, 3, timedelta(hours=2)
    )
    assert (
        rebuilt["new"]["result"]["snapshot_id"]
        == replacements["new"]["result"]["snapshot_id"]
    )


@pytest.mark.parametrize("value", ["x" * 40000, '\\"' * 20000])
def test_tool_page_uses_remaining_request_budget(value):
    """A configured large page is reduced when the actual request has less room."""
    messages = [
        {
            "role": "tool",
            "tool_call_id": "call",
            "content": json.dumps({"result": value}),
        }
    ]
    replacements = paginate_tool_messages(
        messages,
        [],
        RecallSnapshotStore(),
        RecallSnapshotScope("a", "c"),
        3000,
        800,
        3,
        timedelta(hours=2),
    )
    assert replacements["call"]["result"]["content"]
    assert _estimate_serialized_tokens({"messages": messages, "tools": []}) <= 800


@pytest.mark.parametrize("turn_ttl", [None, 3])
async def test_tool_snapshot_scope_expiry_and_refresh(hass, turn_ttl):
    """Wrong scopes cannot browse or renew a snapshot; valid reads refresh TTL."""
    now = datetime(2026, 1, 1, tzinfo=UTC)
    store = RecallSnapshotStore(now=lambda: now)
    runtime = OpenAIServiceRuntime(MagicMock(), tool_snapshots=store)
    hass.config_entries.async_get_entry.return_value.runtime_data = runtime
    scope = RecallSnapshotScope("agent", "conversation")
    result = snapshot_tool_result(
        json.dumps({"result": "x" * 10000}),
        store,
        scope,
        400,
        turn_ttl,
        timedelta(minutes=5),
    )
    function = BrowseToolResultFunction()
    config = {
        "entry_id": "entry",
        "agent_id": "agent",
        "conversation_id": "conversation",
    }
    arguments = {"snapshot_id": result["snapshot_id"], "page": 2}
    for wrong in ({"agent_id": "other"}, {"conversation_id": "other"}):
        denied = await function.execute(hass, {**config, **wrong}, arguments, None, [])
        assert denied["error"]["code"] == "snapshot_not_found"
    now += timedelta(minutes=4)
    page = await function.execute(hass, config, arguments, None, [])
    assert page["ttl_seconds_remaining"] == 300
    assert datetime.fromisoformat(page["expires_at"]) == now + timedelta(minutes=5)
    now += timedelta(minutes=5)
    expired = await function.execute(hass, config, arguments, None, [])
    assert expired["error"]["code"] == "snapshot_not_found"


def test_tool_snapshot_turn_expiry_and_browser_resets_it():
    store = RecallSnapshotStore()
    scope = RecallSnapshotScope("agent", "conversation")
    result = snapshot_tool_result(
        json.dumps({"result": "x" * 3000}), store, scope, 400, 1, timedelta(hours=2)
    )
    store.advance_turn("other")
    store.advance_turn("agent")
    assert store.browse(scope, result["snapshot_id"], 1) is not None
    store.advance_turn("agent")
    store.advance_turn("agent")
    assert store.browse(scope, result["snapshot_id"], 1) is None


@pytest.mark.parametrize(
    "arguments",
    [
        {"snapshot_id": "id", "page": True},
        {"snapshot_id": "id", "page": 0},
        {"snapshot_id": "id", "page": 1, "agent_id": "other"},
    ],
)
async def test_tool_browser_rejects_invalid_arguments(hass, arguments):
    result = await BrowseToolResultFunction().execute(hass, {}, arguments, None, [])
    assert result["error"]["code"] == "invalid_arguments"
    hass.config_entries.async_get_entry.assert_not_called()


@pytest.mark.parametrize("enabled", [True, False])
def test_tool_browser_visibility_is_per_agent(enabled):
    entity = ExtendedOpenAIBaseLLMEntity.__new__(ExtendedOpenAIBaseLLMEntity)
    entity.entry = MagicMock(entry_id="entry", data={})
    entity.subentry = MagicMock(
        subentry_id="agent", data={CONF_TOOL_RESULT_PAGINATION: enabled}
    )
    names = {tool["spec"]["name"] for tool in entity._get_internal_function_tools()}
    assert (BROWSE_TOOL_RESULT_FUNCTION_NAME in names) is enabled
    assert BROWSE_TOOL_RESULT_FUNCTION_NAME in INTERNAL_FUNCTION_NAMES
    spec = build_browse_tool_result_function_tool("entry", "agent")["spec"]
    assert set(spec["parameters"]["properties"]) == {"snapshot_id", "page"}


@pytest.mark.parametrize("explicit_placement", [False, True])
@pytest.mark.parametrize("shorten_tool_ids", [False, True])
async def test_oversized_latest_result_is_paginated_before_model_request(
    hass, explicit_placement, shorten_tool_ids
):
    """A giant newest result reaches the model as a page before compaction runs."""
    entity = ExtendedOpenAIBaseLLMEntity.__new__(ExtendedOpenAIBaseLLMEntity)
    entity.hass = hass
    entity.entity_id = "conversation.test"
    entity.entry = MagicMock(entry_id="entry", data={})
    entity.entry.runtime_data = OpenAIServiceRuntime(MagicMock())
    options = {
        "shorten_tool_call_id": shorten_tool_ids,
        CONF_CONTEXT_THRESHOLD: 4000,
        CONF_MAX_TOKENS: 500,
        CONF_TOOL_RESULT_PAGE_TOKENS: 1000,
    }
    if explicit_placement:
        options["mcp_default_prompt_placement"] = "combined_system"
    entity.subentry = MagicMock(subentry_id="agent", data=options)
    entity._unsupported_params = {}
    entity._async_recall_embedding_memories = AsyncMock(return_value=([], []))
    entity._truncate_message_history = AsyncMock()
    tool = _make_tool_result_content(
        "conversation.test", "call", "report", {"result": "huge report " * 20000}
    )
    chat_log = MagicMock(conversation_id="conversation", unresponded_tool_results=False)
    chat_log.content = [
        conversation.SystemContent(content="Help the user."),
        conversation.UserContent(content="Read the report."),
        tool,
    ]

    async def no_further_tools(*args):
        if False:
            yield

    chat_log.async_add_delta_content_stream = no_further_tools
    with patch(
        "custom_components.extended_openai_conversation.entity.async_create_chat_completion",
        new=AsyncMock(),
    ) as complete:
        await entity._async_handle_chat_log(
            chat_log,
            entity._get_internal_function_tools(),
            [],
            mcp_context=MCPAgentContext(),
        )
    request = complete.await_args.kwargs
    assert (
        _estimate_serialized_tokens(
            {"messages": request["messages"], "tools": request["tools"]}
        )
        + 500
        <= 4000
    )
    payload = _tool_result_data(chat_log.content[-1])["result"]
    assert payload["tool_result_snapshot"] is True
    assert payload["total_pages"] > 1
    entity._truncate_message_history.assert_not_awaited()
