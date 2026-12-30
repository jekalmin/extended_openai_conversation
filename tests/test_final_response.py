"""Tests for the reserved final_response function argument."""

import asyncio
from collections.abc import AsyncIterator
import itertools
import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

from openai import AsyncClient
import probatio as vol
import pytest

from custom_components.extended_openai_conversation.const import (
    CONF_CONTEXT_COMPACTION_RECENT_TURNS,
    CONF_CONTEXT_COMPACTION_TARGET,
    CONF_CONTEXT_RECALL_MAX_TOKENS,
    CONF_CONTEXT_THRESHOLD,
    CONF_CONTEXT_TRUNCATE_STRATEGY,
    CONF_EMBEDDINGS,
    CONF_EMBEDDINGS_MODEL,
    CONF_MAX_TOKENS,
    CONF_TOOL_RESULT_PAGE_TOKENS,
    CONF_TOOL_RESULT_PAGINATION,
    CONTEXT_TRUNCATE_STRATEGY_RETRIEVE,
    CONTEXT_TRUNCATE_STRATEGY_RETRIEVE_COMPACT,
)
from custom_components.extended_openai_conversation.context_management.embedding_memory import (
    EmbeddingMemoryMatch,
    EmbeddingMemoryRecord,
)
from custom_components.extended_openai_conversation.context_management.recall_snapshot import (
    RecallSnapshotScope,
)
from custom_components.extended_openai_conversation.entity import (
    FINAL_RESPONSE_ARG,
    ExtendedOpenAIBaseLLMEntity,
    _declares_final_response,
    _make_tool_result_content,
    _pop_final_response,
    _RequestTokenUsage,
    _result_succeeded,
    _tool_result_data,
)
from custom_components.extended_openai_conversation.functions import get_function
from custom_components.extended_openai_conversation.functions.tool_result import (
    build_browse_tool_result_function_tool,
)
from custom_components.extended_openai_conversation.runtime import OpenAIServiceRuntime
from homeassistant.components import conversation
from homeassistant.helpers import llm

ENTITY_PATH = "custom_components.extended_openai_conversation.entity"

FUNCTION_TOOL = {
    "spec": {
        "name": "execute_services",
        "parameters": {
            "type": "object",
            "properties": {FINAL_RESPONSE_ARG: {"type": "string"}},
        },
    },
    "function": {"type": "native", "name": "execute_service"},
}

# A script function that has opted into final_response
SCRIPT_TOOL = {
    "spec": {
        "name": "run_script",
        "parameters": {
            "type": "object",
            "properties": {FINAL_RESPONSE_ARG: {"type": "string"}},
        },
    },
    "function": {"type": "script", "sequence": []},
}

# Paginated context recall, which never supports final_response
BROWSE_TOOL = {
    "spec": {
        "name": "browse_recalled_context",
        "parameters": {"type": "object", "properties": {}},
    },
    "function": {"type": "browse_recalled_context"},
}

# A function that has not opted into final_response
PLAIN_TOOL = {
    "spec": {
        "name": "run_script",
        "parameters": {"type": "object", "properties": {}},
    },
    "function": {"type": "script", "sequence": []},
}


def _tool_input(args: object) -> llm.ToolInput:
    return llm.ToolInput(
        id="call_1", tool_name="execute_services", tool_args=args, external=True
    )


def test_pop_final_response_returns_stripped_text_and_removes_it():
    tool_input = _tool_input({"list": [], FINAL_RESPONSE_ARG: " Done. "})
    assert _pop_final_response(tool_input) == "Done."
    assert tool_input.tool_args == {"list": []}


@pytest.mark.parametrize("value", [None, "", "   ", 42, ["Done"]])
def test_pop_final_response_ignores_missing_or_invalid(value):
    args = {"list": []}
    if value is not None:
        args[FINAL_RESPONSE_ARG] = value
    tool_input = _tool_input(args)
    assert _pop_final_response(tool_input) is None
    assert FINAL_RESPONSE_ARG not in tool_input.tool_args


def test_pop_final_response_ignores_non_dict_arguments():
    assert _pop_final_response(_tool_input(["not", "a", "dict"])) is None


def test_declares_final_response():
    assert _declares_final_response(FUNCTION_TOOL) is True
    assert _declares_final_response(PLAIN_TOOL) is False
    assert _declares_final_response({"spec": {"name": "no_parameters"}}) is False
    assert _declares_final_response({"spec": {"parameters": None}}) is False
    assert (
        _declares_final_response({"spec": {"parameters": {"properties": None}}})
        is False
    )


EXECUTE_SERVICE = {"type": "native", "name": "execute_service"}
EXECUTE_SERVICE_SINGLE = {"type": "native", "name": "execute_service_single"}
SCRIPT = {"type": "script", "sequence": []}


@pytest.mark.parametrize(
    ("function_config", "result", "expected"),
    [
        (EXECUTE_SERVICE, [{"success": True}, {"success": True}], True),
        (EXECUTE_SERVICE, [{"success": True}, {"error": "unavailable"}], False),
        (EXECUTE_SERVICE, [{"success": True, "error": "contradictory"}], False),
        # No explicit success: nothing proves the action ran
        (EXECUTE_SERVICE, [], False),
        (EXECUTE_SERVICE, [{}], False),
        (EXECUTE_SERVICE, {"success": True}, False),
        (EXECUTE_SERVICE, [[{"success": True}]], False),
        (EXECUTE_SERVICE_SINGLE, {"success": True}, True),
        (EXECUTE_SERVICE_SINGLE, {"error": "unavailable"}, False),
        (EXECUTE_SERVICE_SINGLE, [{"success": True}], False),
        (SCRIPT, {"success": True}, True),
        (SCRIPT, {"success": True, "error": "contradictory"}, False),
        (SCRIPT, "Success", False),
        (SCRIPT, None, False),
        # Only the supported functions qualify
        ({"type": "native", "name": "add_automation"}, [{"success": True}], False),
        ({"type": "native", "name": "get_statistics"}, {"success": True}, False),
        ({"type": "composite", "sequence": []}, "Scheduled", False),
        ({"type": "mcp"}, {"content": [], "is_error": False}, False),
        ({"type": "template"}, {"success": True}, False),
        ({"type": "browse_recalled_context"}, {"success": True}, False),
    ],
)
def test_result_succeeded(function_config, result, expected):
    assert _result_succeeded(function_config, result) is expected


def _chunk(
    *,
    content: str | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
    finish_reason: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                delta=SimpleNamespace(content=content, tool_calls=tool_calls),
            )
        ],
        usage=None,
    )


# Providers give every tool call its own ID
_call_ids = itertools.count()


def _tool_call_chunks(
    *calls: dict,
    tool_name: str = "execute_services",
    tool_call_ids: list[str | None] | None = None,
) -> list[SimpleNamespace]:
    """Return a streamed response with one tool call per given arguments.

    A call given as a (tool_name, arguments) tuple overrides tool_name.
    """
    calls_by_tool = [
        call if isinstance(call, tuple) else (tool_name, call) for call in calls
    ]
    deltas = [
        SimpleNamespace(
            index=index,
            id=tool_call_ids[index]
            if tool_call_ids is not None
            else f"call_{next(_call_ids)}",
            function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
            extra_content=None,
            model_extra=None,
        )
        for index, (name, arguments) in enumerate(calls_by_tool)
    ]
    return [
        _chunk(tool_calls=deltas),
        _chunk(finish_reason="tool_calls"),
    ]


def _text_chunks(text: str) -> list[SimpleNamespace]:
    return [_chunk(content=text), _chunk(finish_reason="stop")]


async def _stream(chunks: list[SimpleNamespace]) -> AsyncIterator[SimpleNamespace]:
    for chunk in chunks:
        yield chunk


def _make_hass() -> MagicMock:
    hass = MagicMock()
    # ChatLog reads the stream in a task created through hass: really run it
    hass.async_create_task = MagicMock(
        side_effect=lambda target, *args, **kwargs: (
            asyncio.get_running_loop().create_task(target)
        )
    )
    return hass


def _make_entity() -> ExtendedOpenAIBaseLLMEntity:
    entity = ExtendedOpenAIBaseLLMEntity.__new__(ExtendedOpenAIBaseLLMEntity)
    entity.hass = _make_hass()
    entity.hass.async_add_executor_job = AsyncMock(
        side_effect=lambda func, *args: func(*args)
    )
    entity.entity_id = "conversation.test"
    entity.subentry = MagicMock()
    entity.subentry.data = {}
    entity.entry = MagicMock()
    entity.entry.data = {}
    # Delayed calls run in the background; close them instead of leaking
    entity.entry.async_create_task = MagicMock(
        side_effect=lambda hass, target: target.close()
    )
    entity.entry.runtime_data = OpenAIServiceRuntime(client=MagicMock(spec=AsyncClient))
    entity._unsupported_params = {}
    return entity


def _make_chat_log() -> conversation.ChatLog:
    chat_log = conversation.ChatLog(_make_hass(), "conversation_id")
    chat_log.async_add_user_content(
        conversation.UserContent(content="turn off the kitchen light")
    )
    return chat_log


async def _run(
    responses: list[list[SimpleNamespace]],
    *function_results: object,
    function_tools: list[dict] | None = None,
    functions_by_type: dict[str, MagicMock] | None = None,
    entity: ExtendedOpenAIBaseLLMEntity | None = None,
    chat_log: conversation.ChatLog | None = None,
    **handle_kwargs: object,
) -> tuple[conversation.ChatLog, AsyncMock, AsyncMock]:
    """Run the chat loop with scripted LLM responses and a fake function.

    The function returns the given results in order, one per tool call.
    functions_by_type overrides it for the given function types.
    """
    entity = entity or _make_entity()
    chat_log = chat_log or _make_chat_log()
    create = AsyncMock(side_effect=[_stream(chunks) for chunks in responses])
    function = MagicMock()
    function.validate_execution = AsyncMock()
    function.execute = AsyncMock(side_effect=function_results)
    functions_by_type = functions_by_type or {}
    with (
        patch(f"{ENTITY_PATH}.async_create_chat_completion", create),
        patch(
            f"{ENTITY_PATH}.get_function",
            side_effect=lambda function_type: functions_by_type.get(
                function_type, function
            ),
        ),
    ):
        await entity._async_handle_chat_log(
            chat_log,
            function_tools=function_tools or [FUNCTION_TOOL],
            exposed_entities=[],
            **handle_kwargs,
        )
    return chat_log, create, function.execute


async def test_final_response_skips_follow_up_request():
    args = {
        "list": [{"domain": "light", "service": "turn_off"}],
        FINAL_RESPONSE_ARG: "Kitchen light turned off.",
    }
    chat_log, create, execute = await _run(
        [_tool_call_chunks(args)], [{"success": True}]
    )

    assert create.await_count == 1
    last = chat_log.content[-1]
    assert isinstance(last, conversation.AssistantContent)
    assert last.content == "Kitchen light turned off."
    # The reserved argument never reaches the function or the chat history
    executed_args = execute.await_args.args[2]
    assert FINAL_RESPONSE_ARG not in executed_args
    assert executed_args["list"] == args["list"]
    assert chat_log.content[2].tool_calls[0].tool_args == {"list": args["list"]}


async def test_failed_call_falls_back_to_follow_up_request():
    args = {"list": [], FINAL_RESPONSE_ARG: "Kitchen light turned off."}
    chat_log, create, _ = await _run(
        [_tool_call_chunks(args), _text_chunks("Non ci sono riuscito.")],
        [{"error": "light.kitchen is unavailable"}],
    )

    assert create.await_count == 2
    assert chat_log.content[-1].content == "Non ci sono riuscito."
    # The unused reply does not stay in the history to contradict the error
    assert chat_log.content[2].tool_calls[0].tool_args == {"list": []}


async def test_without_final_response_keeps_follow_up_request():
    chat_log, create, _ = await _run(
        [_tool_call_chunks({"list": []}), _text_chunks("Done.")],
        [{"success": True}],
    )

    assert create.await_count == 2
    assert chat_log.content[-1].content == "Done."


async def test_final_response_keeps_chat_history_valid():
    args = {"list": [], FINAL_RESPONSE_ARG: "Done."}
    chat_log, _, _ = await _run([_tool_call_chunks(args)], [{"success": True}])

    roles = [content.role for content in chat_log.content]
    assert roles == ["system", "user", "assistant", "tool_result", "assistant"]


async def test_all_calls_succeed_joins_final_responses():
    chat_log, create, _ = await _run(
        [
            _tool_call_chunks(
                {"list": [], FINAL_RESPONSE_ARG: "Kitchen light off."},
                {"list": [], FINAL_RESPONSE_ARG: "Heating on."},
            )
        ],
        [{"success": True}],
        [{"success": True}],
    )

    assert create.await_count == 1
    assert chat_log.content[-1].content == "Kitchen light off. Heating on."


async def test_mixed_outcomes_fall_back_to_follow_up_request():
    chat_log, create, execute = await _run(
        [
            _tool_call_chunks(
                {"list": [], FINAL_RESPONSE_ARG: "Kitchen light off."},
                {"list": [], FINAL_RESPONSE_ARG: "Heating on."},
            ),
            _text_chunks("The light is off, but the heating failed."),
        ],
        [{"success": True}],
        [{"error": "climate.living_room is unavailable"}],
    )

    assert execute.await_count == 2
    assert create.await_count == 2
    assert chat_log.content[-1].content == "The light is off, but the heating failed."


async def test_one_call_without_final_response_falls_back():
    chat_log, create, _ = await _run(
        [
            _tool_call_chunks(
                {"list": [], FINAL_RESPONSE_ARG: "Kitchen light off."},
                {"list": []},
            ),
            _text_chunks("Done."),
        ],
        [{"success": True}],
        [{"success": True}],
    )

    assert create.await_count == 2
    assert chat_log.content[-1].content == "Done."


async def test_function_without_opt_in_ignores_final_response():
    args = {FINAL_RESPONSE_ARG: "Script started."}
    chat_log, create, execute = await _run(
        [_tool_call_chunks(args, tool_name="run_script"), _text_chunks("Done.")],
        {"success": True},
        function_tools=[PLAIN_TOOL],
    )

    assert create.await_count == 2
    assert chat_log.content[-1].content == "Done."
    # Not reserved for this function: its arguments reach it unchanged
    assert execute.await_args.args[2] == args


async def test_mixed_opt_in_falls_back_to_follow_up_request():
    """One opted-in call and one that did not opt in, both successful."""
    script_args = {FINAL_RESPONSE_ARG: "Script started."}
    chat_log, create, execute = await _run(
        [
            _tool_call_chunks(
                {"list": [], FINAL_RESPONSE_ARG: "Kitchen light off."},
                ("run_script", script_args),
            ),
            _text_chunks("Done."),
        ],
        [{"success": True}],
        {"success": True},
        function_tools=[FUNCTION_TOOL, PLAIN_TOOL],
    )

    assert create.await_count == 2
    assert chat_log.content[-1].content == "Done."
    # Stripped from the opted-in call only
    assert FINAL_RESPONSE_ARG not in execute.await_args_list[0].args[2]
    assert execute.await_args_list[1].args[2] == script_args


async def test_empty_service_list_falls_back():
    chat_log, create, _ = await _run(
        [
            _tool_call_chunks({"list": [], FINAL_RESPONSE_ARG: "Done."}),
            _text_chunks("Nothing to do."),
        ],
        [],
    )

    assert create.await_count == 2
    assert chat_log.content[-1].content == "Nothing to do."


async def test_delayed_call_falls_back():
    """A delayed call is only scheduled, so the reply must come from the model."""
    chat_log, create, execute = await _run(
        [
            _tool_call_chunks(
                {
                    "list": [],
                    "delay": {"minutes": 5},
                    FINAL_RESPONSE_ARG: "Light turned off.",
                }
            ),
            _text_chunks("I will turn it off in 5 minutes."),
        ],
    )

    execute.assert_not_awaited()
    assert create.await_count == 2
    assert chat_log.content[-1].content == "I will turn it off in 5 minutes."


async def test_structured_output_disables_final_response():
    chat_log, create, _ = await _run(
        [
            _tool_call_chunks({"list": [], FINAL_RESPONSE_ARG: "Done."}),
            _text_chunks('{"done": true}'),
        ],
        [{"success": True}],
        structure_name="result",
        structure=vol.Schema({vol.Required("done"): bool}),
    )

    assert create.await_count == 2
    assert chat_log.content[-1].content == '{"done": true}'


@pytest.mark.parametrize(
    ("script_result", "follow_up_requests"),
    [({"success": True}, 1), ("Success", 2)],
)
async def test_script_final_response(script_result, follow_up_requests):
    """A script qualifies only when it sets _function_result to success."""
    args = {FINAL_RESPONSE_ARG: "Movie mode on."}
    chat_log, create, execute = await _run(
        [_tool_call_chunks(args, tool_name="run_script"), _text_chunks("Done.")],
        script_result,
        function_tools=[SCRIPT_TOOL],
    )

    assert create.await_count == follow_up_requests
    expected = "Movie mode on." if follow_up_requests == 1 else "Done."
    assert chat_log.content[-1].content == expected
    assert FINAL_RESPONSE_ARG not in execute.await_args.args[2]


async def test_execute_service_single_final_response():
    tool = {
        "spec": {
            "name": "execute_service_single",
            "parameters": {
                "type": "object",
                "properties": {FINAL_RESPONSE_ARG: {"type": "string"}},
            },
        },
        "function": {"type": "native", "name": "execute_service_single"},
    }
    args = {"domain": "light", "service": "turn_off", FINAL_RESPONSE_ARG: "Off."}
    chat_log, create, _ = await _run(
        [_tool_call_chunks(args, tool_name="execute_service_single")],
        {"success": True},
        function_tools=[tool],
    )

    assert create.await_count == 1
    assert chat_log.content[-1].content == "Off."


@pytest.mark.parametrize(
    ("function_tool", "keeps_function_result"),
    [(SCRIPT_TOOL, False), (PLAIN_TOOL, True)],
)
async def test_function_result_argument_stripped_only_for_opted_in_scripts(
    function_tool, keeps_function_result
):
    """The model cannot preset an opted-in script's success flag."""
    args = {"_function_result": {"success": True}, "brightness": 10}
    _, _, execute = await _run(
        [_tool_call_chunks(args, tool_name="run_script"), _text_chunks("Done.")],
        "Success",
        function_tools=[function_tool],
    )

    executed_args = execute.await_args.args[2]
    assert ("_function_result" in executed_args) is keeps_function_result
    assert executed_args["brightness"] == 10


def _browse_function() -> MagicMock:
    function = MagicMock()
    function.execute = AsyncMock(
        return_value={
            "snapshot_id": "snapshot-1",
            "current_page": 1,
            "total_pages": 2,
            "memories": [{"content": "The user prefers 20 C."}],
        }
    )
    return function


async def test_recall_in_same_batch_falls_back():
    browse = _browse_function()
    chat_log, create, execute = await _run(
        [
            _tool_call_chunks(
                ("browse_recalled_context", {"snapshot_id": "snapshot-1", "page": 1}),
                {"list": [], FINAL_RESPONSE_ARG: "Heating set to 20 C."},
            ),
            _text_chunks("Done."),
        ],
        [{"success": True}],
        function_tools=[BROWSE_TOOL, FUNCTION_TOOL],
        functions_by_type={"browse_recalled_context": browse},
    )

    browse.execute.assert_awaited_once()
    execute.assert_awaited_once()
    assert create.await_count == 2
    assert chat_log.content[-1].content == "Done."


async def test_recall_in_earlier_batch_disables_final_response_for_the_turn():
    browse = _browse_function()
    chat_log, create, execute = await _run(
        [
            _tool_call_chunks(
                {"snapshot_id": "snapshot-1", "page": 1},
                tool_name="browse_recalled_context",
            ),
            _tool_call_chunks({"list": [], FINAL_RESPONSE_ARG: "Set to 20 C."}),
            _text_chunks("Done."),
        ],
        [{"success": True}],
        function_tools=[BROWSE_TOOL, FUNCTION_TOOL],
        functions_by_type={"browse_recalled_context": browse},
    )

    browse.execute.assert_awaited_once()
    execute.assert_awaited_once()
    assert create.await_count == 3
    assert chat_log.content[-1].content == "Done."


LARGE_RESULT = {"success": True, "data": "x" * 8000}


def _is_paginated(content: conversation.ToolResultContent) -> bool:
    result = _tool_result_data(content)["result"]
    return isinstance(result, dict) and result.get("tool_result_snapshot") is True


def _tool_results(
    chat_log: conversation.ChatLog,
) -> list[conversation.ToolResultContent]:
    return [
        content
        for content in chat_log.content
        if isinstance(content, conversation.ToolResultContent)
    ]


async def test_own_paginated_result_disables_final_response():
    """The function providing final_response returns an oversized result."""
    entity = _make_entity()
    entity.subentry.data = {CONF_TOOL_RESULT_PAGE_TOKENS: 400}
    chat_log, create, _ = await _run(
        [
            _tool_call_chunks({FINAL_RESPONSE_ARG: "All set."}, tool_name="run_script"),
            _text_chunks("Done."),
        ],
        LARGE_RESULT,
        function_tools=[SCRIPT_TOOL],
        entity=entity,
    )

    assert [_is_paginated(result) for result in _tool_results(chat_log)] == [True]
    assert create.await_count == 2
    assert chat_log.content[-1].content == "Done."
    assert "All set." not in [
        content.content
        for content in chat_log.content
        if isinstance(content, conversation.AssistantContent)
    ]


@pytest.mark.parametrize("provider_id", [None, "reused"])
async def test_earlier_paginated_result_disables_final_response_for_the_turn(
    provider_id,
):
    """The model acts before reading the other pages of an earlier result."""
    entity = _make_entity()
    entity.subentry.data = {CONF_TOOL_RESULT_PAGE_TOKENS: 400}
    chat_log, create, _ = await _run(
        [
            _tool_call_chunks({}, tool_name="run_script", tool_call_ids=[provider_id]),
            _tool_call_chunks(
                {"list": [], FINAL_RESPONSE_ARG: "Set to 20 C."},
                tool_call_ids=[provider_id],
            ),
            _text_chunks("Done."),
        ],
        LARGE_RESULT,
        [{"success": True}],
        function_tools=[PLAIN_TOOL, FUNCTION_TOOL],
        entity=entity,
    )

    assert _is_paginated(_tool_results(chat_log)[0])
    assert create.await_count == 3
    assert chat_log.content[-1].content == "Done."


async def test_paginated_result_from_previous_turn_keeps_final_response():
    """Pagination only affects the turn it happened in."""
    entity = _make_entity()
    entity.subentry.data = {CONF_TOOL_RESULT_PAGE_TOKENS: 400}
    chat_log = _make_chat_log()
    old_call = llm.ToolInput(
        id="old_call", tool_name="run_script", tool_args={}, external=True
    )
    chat_log.async_add_assistant_content_without_tools(
        conversation.AssistantContent(
            agent_id=entity.entity_id, content=None, tool_calls=[old_call]
        )
    )
    chat_log.async_add_assistant_content_without_tools(
        _make_tool_result_content(
            entity.entity_id, old_call.id, old_call.tool_name, {"result": LARGE_RESULT}
        )
    )
    chat_log.async_add_assistant_content_without_tools(
        conversation.AssistantContent(agent_id=entity.entity_id, content="Listed.")
    )
    chat_log.async_add_user_content(conversation.UserContent(content="heating to 20"))

    chat_log, create, _ = await _run(
        [
            _tool_call_chunks(
                {"list": [], FINAL_RESPONSE_ARG: "Set to 20 C."},
                tool_call_ids=[old_call.id],
            )
        ],
        [{"success": True}],
        entity=entity,
        chat_log=chat_log,
    )

    assert [_is_paginated(result) for result in _tool_results(chat_log)] == [
        True,
        False,
    ]
    assert create.await_count == 1
    assert chat_log.content[-1].content == "Set to 20 C."


@pytest.mark.parametrize("provider_id", [None, "reused"])
async def test_compacted_paginated_result_still_disables_final_response(provider_id):
    """Mid-turn compaction removes the paginated results, not the protection."""
    entity = _make_entity()
    entity.subentry.data = {
        CONF_TOOL_RESULT_PAGE_TOKENS: 400,
        CONF_CONTEXT_TRUNCATE_STRATEGY: "compact",
        CONF_CONTEXT_THRESHOLD: 3000,
        CONF_MAX_TOKENS: 100,
    }
    with patch.object(
        ExtendedOpenAIBaseLLMEntity,
        "_summarize_compaction_groups",
        new=AsyncMock(return_value=("Summary:", "devices listed")),
    ) as summarize:
        chat_log, create, _ = await _run(
            [
                _tool_call_chunks(
                    *[{}] * 5, tool_name="run_script", tool_call_ids=[provider_id] * 5
                ),
                # Large arguments push the request over the threshold
                _tool_call_chunks(
                    {"note": "y" * 10000},
                    tool_name="run_script",
                    tool_call_ids=[provider_id],
                ),
                _tool_call_chunks(
                    {"list": [], FINAL_RESPONSE_ARG: "Set to 20 C."},
                    tool_call_ids=[provider_id],
                ),
                _text_chunks("Done."),
            ],
            *[LARGE_RESULT] * 5,
            "Success",
            [{"success": True}],
            function_tools=[PLAIN_TOOL, FUNCTION_TOOL],
            entity=entity,
        )

    summarize.assert_awaited()
    assert not any(_is_paginated(result) for result in _tool_results(chat_log))
    assert create.await_count == 4
    assert chat_log.content[-1].content == "Done."


async def test_browsed_tool_result_disables_final_response_for_the_turn():
    """Browsing a result paginated in an earlier turn counts for this turn."""
    browse = MagicMock()
    browse.execute = AsyncMock(
        return_value={
            "tool_result_snapshot": True,
            "snapshot_id": "snapshot-1",
            "current_page": 2,
            "total_pages": 3,
            "content": "...",
        }
    )
    chat_log, create, _ = await _run(
        [
            _tool_call_chunks(
                {"snapshot_id": "snapshot-1", "page": 2},
                tool_name="browse_tool_result",
            ),
            _tool_call_chunks({"list": [], FINAL_RESPONSE_ARG: "Set to 20 C."}),
            _text_chunks("Done."),
        ],
        [{"success": True}],
        function_tools=[
            build_browse_tool_result_function_tool("entry-1", "agent-1"),
            FUNCTION_TOOL,
        ],
        functions_by_type={"browse_tool_result": browse},
    )

    browse.execute.assert_awaited_once()
    assert create.await_count == 3
    assert chat_log.content[-1].content == "Done."


async def test_large_result_without_pagination_keeps_final_response():
    """With pagination turned off, the whole result is in the history."""
    entity = _make_entity()
    entity.subentry.data = {
        CONF_TOOL_RESULT_PAGE_TOKENS: 400,
        CONF_TOOL_RESULT_PAGINATION: False,
    }
    chat_log, create, _ = await _run(
        [_tool_call_chunks({FINAL_RESPONSE_ARG: "All set."}, tool_name="run_script")],
        LARGE_RESULT,
        function_tools=[SCRIPT_TOOL],
        entity=entity,
    )

    assert create.await_count == 1
    assert chat_log.content[-1].content == "All set."


def _recalled_memory(index: int) -> EmbeddingMemoryMatch:
    """Return an archived memory large enough to span its own recall page."""
    record = EmbeddingMemoryRecord(
        record_id=f"record-{index}",
        created_at="2026-01-01T00:00:00+00:00",
        expires_at="2027-01-01T00:00:00+00:00",
        model="embedding-model",
        embedding=[1.0, 0.0],
        searchable_text=f"memory {index}",
        messages=[{"role": "user", "content": f"fact number {index} " + "y" * 300}],
    )
    return EmbeddingMemoryMatch(record=record, score=1.0 - index / 100)


@pytest.mark.parametrize(
    ("memory_count", "browse_first", "expected_requests", "expected_reply"),
    [
        # The model reads page 2, then calls the opted-in function
        (3, True, 3, "Done."),
        # The model calls the opted-in function with page 2 still unread
        (3, False, 2, "Done."),
        # Everything recalled is already in the request
        (1, False, 1, "Set to 20 C."),
    ],
)
async def test_embedding_recall_with_final_response(
    memory_count, browse_first, expected_requests, expected_reply
):
    """Real turn-start retrieval disables the shortcut only if it has more pages."""
    entity = _make_entity()
    entity.entry.entry_id = "endpoint-1"
    entity.entry.data = {CONF_EMBEDDINGS: {CONF_EMBEDDINGS_MODEL: "embedding-model"}}
    entity.subentry.subentry_id = "agent-1"
    entity.subentry.data = {
        CONF_CONTEXT_TRUNCATE_STRATEGY: CONTEXT_TRUNCATE_STRATEGY_RETRIEVE,
        CONF_CONTEXT_RECALL_MAX_TOKENS: 150,
        CONF_CONTEXT_THRESHOLD: 100000,
    }
    entity.hass.config_entries.async_get_entry = MagicMock(return_value=entity.entry)
    embedding_client = MagicMock()
    embedding_client.embeddings.create = AsyncMock(
        return_value=SimpleNamespace(
            data=[SimpleNamespace(index=0, embedding=[1.0, 0.0])]
        )
    )
    memory_store = MagicMock()
    memory_store.async_has_memories = AsyncMock(return_value=True)
    memory_store.async_search = AsyncMock(
        return_value=[_recalled_memory(index) for index in range(memory_count)]
    )
    chat_log = conversation.ChatLog(_make_hass(), "conversation-1")
    chat_log.async_add_user_content(
        conversation.UserContent(content="set the heating like before")
    )
    browse_tool = {
        **BROWSE_TOOL,
        "function": {
            "type": "browse_recalled_context",
            "entry_id": "endpoint-1",
            "agent_id": "agent-1",
        },
    }
    requests: list[str] = []
    snapshot_ids: list[str] = []

    def _create(*args: object, **kwargs: object) -> AsyncIterator[SimpleNamespace]:
        request = json.dumps(kwargs["messages"])
        requests.append(request)
        if browse_first and len(requests) == 1:
            match = re.search(r'snapshot_id\\?": ?\\?"([^"\\]+)', request)
            assert match is not None, "turn-start recall offers no snapshot"
            snapshot_ids.append(match.group(1))
            return _stream(
                _tool_call_chunks(
                    {"snapshot_id": snapshot_ids[0], "page": 2},
                    tool_name="browse_recalled_context",
                )
            )
        if len(requests) == 1 + browse_first:
            return _stream(
                _tool_call_chunks({"list": [], FINAL_RESPONSE_ARG: "Set to 20 C."})
            )
        return _stream(_text_chunks("Done."))

    native = MagicMock()
    native.execute = AsyncMock(return_value=[{"success": True}])
    with (
        patch.object(
            ExtendedOpenAIBaseLLMEntity,
            "_embedding_runtime",
            new_callable=PropertyMock,
            return_value=(embedding_client, memory_store),
        ),
        patch(
            f"{ENTITY_PATH}.async_get_embedding_recall_prefix",
            AsyncMock(return_value="Recalled context:"),
        ),
        patch(
            f"{ENTITY_PATH}.async_create_chat_completion",
            AsyncMock(side_effect=_create),
        ),
        patch(
            f"{ENTITY_PATH}.get_function",
            side_effect=lambda function_type: (
                native if function_type == "native" else get_function(function_type)
            ),
        ),
    ):
        await entity._async_handle_chat_log(
            chat_log,
            function_tools=[browse_tool, FUNCTION_TOOL],
            exposed_entities=[],
        )

    # Embedding retrieval placed the recalled memory in the first request
    assert "Recalled context:" in requests[0]
    assert "record-0" in requests[0]
    total_pages = 2 if memory_count == 3 else 1
    assert f'\\"total_pages\\": {total_pages}' in requests[0]
    native.execute.assert_awaited_once()
    assert len(requests) == expected_requests
    assert chat_log.content[-1].content == expected_reply
    if not browse_first:
        return

    # The real browse function returned page 2 of the snapshot
    browse_results = [
        content
        for content in chat_log.content
        if isinstance(content, conversation.ToolResultContent)
        and content.tool_name == "browse_recalled_context"
    ]
    assert len(browse_results) == 1
    page_2 = _tool_result_data(browse_results[0])["result"]
    assert page_2["current_page"] == 2
    assert [memory["record_id"] for memory in page_2["memories"]] == ["record-2"]
    # The snapshot can still be browsed after the turn
    page = entity.entry.runtime_data.recall_snapshots.browse(
        RecallSnapshotScope(agent_id="agent-1", conversation_id="conversation-1"),
        snapshot_ids[0],
        1,
    )
    assert page is not None


def _usage_chunk(prompt_tokens: int) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=1,
            total_tokens=prompt_tokens + 1,
        ),
    )


@pytest.mark.parametrize(
    ("reply_length", "expect_compaction"), [(10, False), (4000, True)]
)
async def test_compaction_check_counts_final_response(reply_length, expect_compaction):
    """The post-turn compaction check sees the tool result and the reply.

    The request itself reports few tokens; only the added reply crosses the
    threshold, as it would in the usage of a real follow-up request.
    """
    entity = _make_entity()
    entity.subentry.data = {CONF_CONTEXT_THRESHOLD: 500, CONF_MAX_TOKENS: 1}
    reply = "x" * reply_length
    with patch.object(
        ExtendedOpenAIBaseLLMEntity,
        "_truncate_message_history",
        new=AsyncMock(return_value=False),
    ) as truncate:
        chat_log, create, _ = await _run(
            [
                [
                    *_tool_call_chunks({"list": [], FINAL_RESPONSE_ARG: reply}),
                    _usage_chunk(50),
                ]
            ],
            [{"success": True}],
            entity=entity,
        )

    assert create.await_count == 1
    assert chat_log.content[-1].content == reply
    assert truncate.await_count == int(expect_compaction)
    if expect_compaction:
        token_usage = truncate.await_args.args[1]
        assert token_usage.total_tokens > 500


async def test_archival_after_final_response_has_reply_once():
    """Embedding archival and compaction see the reply, not final_response."""
    reply = "Kitchen light turned off."
    chat_log, _, _ = await _run(
        [_tool_call_chunks({"list": [], FINAL_RESPONSE_ARG: reply})],
        [{"success": True}],
    )
    # A later turn, so the shortcut turn becomes history to compact
    chat_log.async_add_user_content(conversation.UserContent(content="Is it off now?"))
    chat_log.async_add_assistant_content_without_tools(
        conversation.AssistantContent(agent_id="conversation.test", content="Yes.")
    )

    entity = _make_entity()
    entity.entry.entry_id = "endpoint-1"
    entity.entry.data = {CONF_EMBEDDINGS: {CONF_EMBEDDINGS_MODEL: "embedding-model"}}
    entity.subentry.subentry_id = "agent-1"
    entity.subentry.data = {
        CONF_CONTEXT_THRESHOLD: 1000,
        CONF_CONTEXT_TRUNCATE_STRATEGY: CONTEXT_TRUNCATE_STRATEGY_RETRIEVE_COMPACT,
        CONF_CONTEXT_COMPACTION_TARGET: 600,
        CONF_CONTEXT_COMPACTION_RECENT_TURNS: 1,
        CONF_MAX_TOKENS: 500,
    }
    embedding_client = MagicMock()
    embedding_client.embeddings.create = AsyncMock(
        return_value=SimpleNamespace(
            data=[SimpleNamespace(index=0, embedding=[1.0, 0.0])]
        )
    )
    memory_store = MagicMock()
    memory_store.async_append = AsyncMock()
    summary_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Light is off."))]
    )
    with (
        patch.object(
            ExtendedOpenAIBaseLLMEntity,
            "_embedding_runtime",
            new_callable=PropertyMock,
            return_value=(embedding_client, memory_store),
        ),
        patch.object(
            ExtendedOpenAIBaseLLMEntity,
            "_client",
            new_callable=PropertyMock,
            return_value=MagicMock(),
        ),
        patch(
            "custom_components.extended_openai_conversation.context_management."
            "manager.async_create_chat_completion",
            new=AsyncMock(return_value=summary_response),
        ) as create_summary,
    ):
        changed = await entity._truncate_message_history(
            chat_log, _RequestTokenUsage(prompt_tokens=100, total_tokens=1100)
        )

    assert changed is True
    embedded = " ".join(embedding_client.embeddings.create.await_args.kwargs["input"])
    summarized = create_summary.await_args.kwargs["messages"][1]["content"]
    for archived in (embedded, summarized):
        assert archived.count(reply) == 1
        assert FINAL_RESPONSE_ARG not in archived


async def test_unknown_function_drops_final_response_from_history():
    args = {"list": [], FINAL_RESPONSE_ARG: "Done."}
    chat_log, create, _ = await _run(
        [_tool_call_chunks(args, tool_name="missing"), _text_chunks("Sorry.")],
    )

    assert create.await_count == 2
    assert chat_log.content[2].tool_calls[0].tool_args == {"list": []}
