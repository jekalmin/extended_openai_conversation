"""Result-scoped media survives duplicate provider IDs and history rebuilds."""

import asyncio
import base64
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.extended_openai_conversation.context_management.compaction import (
    _intra_turn_reduction,
)
from custom_components.extended_openai_conversation.entity import (
    ExtendedOpenAIBaseLLMEntity,
    MCPAgentContext,
    _convert_content_to_param,
    _extract_mcp_media_content,
    _make_tool_result_content,
    _RequestTokenUsage,
)
from custom_components.extended_openai_conversation.runtime import OpenAIServiceRuntime
from homeassistant.components import conversation
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm


def _mcp_result(label, kind):
    content = [{"type": "text", "text": label}]
    if kind != "text":
        content.append(
            {
                "type": kind,
                "mimeType": "image/png" if kind == "image" else "audio/wav",
                "data": base64.b64encode(label.encode()).decode(),
            }
        )
    return {"content": content, "is_error": False}


def _native_parts(messages):
    return [
        part
        for message in messages
        if message["role"] == "user" and isinstance(message.get("content"), list)
        for part in message["content"]
        if part["type"] != "text"
    ]


def test_result_media_survives_moves_replacement_and_removal():
    """Stable IDs bind media after history moves or replaces a result object."""
    media_by_id = {}
    results = []
    parts = []
    for label, kind in (("first", "image"), ("second", "audio"), ("third", "text")):
        data, media = _extract_mcp_media_content(_mcp_result(label, kind))
        result = _make_tool_result_content("agent", label, "mcp", {"result": data})
        results.append(result)
        parts.append(media)
        if media:
            media_by_id[result.tool_call_id] = media

    # Compaction can move a retained object to a position previously occupied by
    # another result, or remove its neighbour entirely.
    contents = [results[2], results[1]]
    assert (
        _native_parts(_convert_content_to_param(contents, tool_media_parts=media_by_id))
        == parts[1]
    )

    replacement = _make_tool_result_content(
        "agent", "second", "mcp", {"result": "page"}
    )
    contents[1] = replacement
    assert (
        _native_parts(_convert_content_to_param(contents, tool_media_parts=media_by_id))
        == parts[1]
    )
    assert (
        _native_parts(
            _convert_content_to_param([results[2]], tool_media_parts=media_by_id)
        )
        == []
    )


async def test_intra_turn_compaction_keeps_only_retained_result_media():
    """Actual intra-turn reduction moves the newest result without losing its media."""
    entity = ExtendedOpenAIBaseLLMEntity.__new__(ExtendedOpenAIBaseLLMEntity)
    entity.entity_id = "conversation.test"
    entity.subentry = MagicMock(data={"context_truncate_strategy": ["compact"]})
    entity._compaction_max_tokens = MagicMock(return_value=500)
    entity._summarize_compaction_groups = AsyncMock(
        return_value=("Summary", "Earlier capture")
    )
    chat_log = MagicMock()
    chat_log.content = [
        conversation.SystemContent(content="Help the user."),
        conversation.UserContent(content="Capture both sources."),
    ]
    media_by_id = {}
    results = []
    for label, kind in (("first", "image"), ("second", "audio")):
        chat_log.content.append(
            conversation.AssistantContent(
                agent_id=entity.entity_id,
                tool_calls=[
                    llm.ToolInput(
                        id=label, tool_name="mcp", tool_args={}, external=True
                    )
                ],
            )
        )
        data, media = _extract_mcp_media_content(_mcp_result(label, kind))
        result = _make_tool_result_content(
            entity.entity_id, label, "mcp", {"result": data}
        )
        media_by_id[result.tool_call_id] = media
        results.append(result)
        chat_log.content.append(result)

    assert await entity._reduce_intra_turn_history(
        chat_log, _RequestTokenUsage(prompt_tokens=10000)
    )
    assert any(content is results[1] for content in chat_log.content)
    assert not any(content is results[0] for content in chat_log.content)
    assert (
        _native_parts(
            _convert_content_to_param(chat_log.content, tool_media_parts=media_by_id)
        )
        == media_by_id[results[1].tool_call_id]
    )


@pytest.mark.parametrize("results_returned", [1, 2])
def test_legacy_duplicate_ids_do_not_make_incomplete_exchange_compactable(
    results_returned,
):
    """Legacy history needs one result per invocation, not just matching ID sets."""
    contents = [
        conversation.UserContent(content="Capture sources."),
        conversation.AssistantContent(
            agent_id="agent",
            tool_calls=[
                llm.ToolInput(id="legacy", tool_name="mcp", tool_args={}, external=True)
                for _ in range(2)
            ],
        ),
        *[
            _make_tool_result_content("agent", "legacy", "mcp", {})
            for _ in range(results_returned)
        ],
        conversation.AssistantContent(
            agent_id="agent",
            tool_calls=[
                llm.ToolInput(id="latest", tool_name="mcp", tool_args={}, external=True)
            ],
        ),
        _make_tool_result_content("agent", "latest", "mcp", {}),
    ]
    reduction = _intra_turn_reduction(contents)
    assert (reduction is not None) == (results_returned == 2)


def _provider_stream(calls, call_id, *, arguments=None):
    """Build a provider stream; None deliberately models an omitted call ID."""

    async def chunks():
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls" if calls else "stop",
                    delta=SimpleNamespace(
                        content=None if calls else "Done",
                        tool_calls=[
                            SimpleNamespace(
                                index=index,
                                id=call_id,
                                function=SimpleNamespace(
                                    name="mcp",
                                    arguments=json.dumps(
                                        {"sample": sample, **(arguments or {})}
                                    ),
                                ),
                                extra_content={"source": sample},
                            )
                            for index, sample in enumerate(calls)
                        ],
                    ),
                )
            ],
            usage=None,
        )

    return chunks()


def _media_chat(hass, options):
    """Use HA's real chat log with only endpoint/function responses mocked."""
    entity = ExtendedOpenAIBaseLLMEntity.__new__(ExtendedOpenAIBaseLLMEntity)
    entity.hass = hass
    entity.entity_id = "conversation.test"
    entity.entry = MagicMock(entry_id="entry", data={})
    entity.entry.runtime_data = OpenAIServiceRuntime(MagicMock())
    entity.subentry = MagicMock(subentry_id="agent", data=options)
    entity._unsupported_params = {}
    entity._async_recall_embedding_memories = AsyncMock(return_value=([], []))
    entity._truncate_message_history = AsyncMock(return_value=False)
    hass.async_create_task.side_effect = lambda target, **kwargs: (
        asyncio.get_running_loop().create_task(target)
    )
    return entity, conversation.ChatLog(hass, "conversation")


@pytest.mark.parametrize("call_id", ["repeated", None])
@pytest.mark.parametrize("same_batch", [False, True])
@pytest.mark.parametrize(
    "kinds",
    [("image", "image"), ("image", "audio"), ("image", "text"), ("text", "image")],
)
@pytest.mark.parametrize("shorten_ids", [False, True])
@pytest.mark.parametrize("paginate", [False, True])
async def test_chat_loop_media_is_bound_to_each_result(
    hass, call_id, same_batch, kinds, shorten_ids, paginate
):
    """Real extraction and streaming keep media isolated across calls and rebuilds."""
    entity, chat_log = _media_chat(
        hass,
        {
            "shorten_tool_call_id": shorten_ids,
            "tool_result_pagination": paginate,
            "tool_result_page_tokens": 1000,
            "context_threshold": 30000,
            "max_tokens": 500,
        },
    )
    # Old text-only history must never acquire media from a new matching ID.
    chat_log.content[:] = [
        conversation.SystemContent(content="Help the user."),
        _make_tool_result_content(
            "agent", call_id or "", "mcp", {"result": "old text"}
        ),
        conversation.UserContent(content="Capture both sources."),
    ]
    batches = []
    requests = []

    async def complete(*args, **kwargs):
        requests.append(deepcopy(kwargs["messages"]))
        return _provider_stream(batches.pop(0), call_id)

    returned = []

    async def execute(hass, config, arguments, *args):
        index = arguments["sample"]
        result = _mcp_result(str(index), kinds[index])
        # Force pagination to replace each history result object, including on
        # the rebuild before the final (text-only) response.
        if paginate:
            result["content"][0]["text"] += " large report" * 1500
        returned.append(result)
        return result

    function = MagicMock(execute=AsyncMock(side_effect=execute))
    tool = {
        "spec": {"name": "mcp", "parameters": {"type": "object"}},
        "function": {"type": "mcp"},
    }
    with (
        patch(
            "custom_components.extended_openai_conversation.entity.async_create_chat_completion",
            side_effect=complete,
        ),
        patch(
            "custom_components.extended_openai_conversation.entity.get_function",
            return_value=function,
        ),
    ):
        for turn in range(2):
            if turn:
                chat_log.async_add_user_content(
                    conversation.UserContent(content="Capture again.")
                )
            batches[:] = [[0, 1], []] if same_batch else [[0], [1], []]
            requests.clear()
            returned.clear()
            await entity._async_handle_chat_log(
                chat_log, [tool], [], mcp_context=MCPAgentContext()
            )

            expected = [
                part
                for result in returned
                for part in _extract_mcp_media_content(result)[1]
            ]
            assert len(requests) == (2 if same_batch else 3)
            assert _native_parts(requests[0]) == []
            if not same_batch:
                assert (
                    _native_parts(requests[1])
                    == _extract_mcp_media_content(returned[0])[1]
                )
            assert _native_parts(requests[-1]) == expected
            calls = [
                call
                for content in chat_log.content
                if isinstance(content, conversation.AssistantContent)
                for call in content.tool_calls or []
            ]
            assert len({call.id for call in calls}) == len(calls)
            assert all(call.id and call.id != (call_id or "") for call in calls)
            results = [
                content
                for content in chat_log.content
                if isinstance(content, conversation.ToolResultContent)
            ]
            assert [call.id for call in calls] == [
                content.tool_call_id for content in results[1:]
            ]
            for content in chat_log.content:
                if (
                    isinstance(content, conversation.AssistantContent)
                    and content.tool_calls
                ):
                    assert content.native["tool_call_extra_content_by_id"] == {
                        call.id: {"source": call.tool_args["sample"]}
                        for call in content.tool_calls
                    }
            # New media never reaches the old orphan result or earlier turns.
            assert _native_parts(_convert_content_to_param(chat_log.content)) == []


@pytest.mark.parametrize("compaction", ["normal", "intra", "failed"])
async def test_media_is_pruned_only_after_successful_compaction(hass, compaction):
    """Drop removed media, retain current media, and never release reserved IDs."""
    entity, chat_log = _media_chat(
        hass,
        {
            "context_truncate_strategy": ["compact"],
            "context_threshold": 3000,
            "max_tokens": 100,
            "tool_result_pagination": False,
        },
    )
    entity._compaction_max_tokens = MagicMock(return_value=500)
    entity._summarize_compaction_groups = AsyncMock(
        return_value=("Summary", "Earlier captures")
    )
    chat_log.content[:] = [
        conversation.SystemContent(content="Help the user."),
        conversation.UserContent(content="Capture the sources."),
    ]

    async def reduce_old_history(*args, **kwargs):
        # Simulate a successful normal reduction; the intra case below uses the
        # real intra-turn reduction with the same retained results.
        latest_call_index = next(
            index
            for index, content in enumerate(chat_log.content)
            if isinstance(content, conversation.AssistantContent)
            and content.tool_calls
            and content.tool_calls[0].tool_args["sample"] == 5
        )
        chat_log.content[2:latest_call_index] = [
            conversation.AssistantContent(
                agent_id=entity.entity_id, content="Earlier captures"
            )
        ]
        return True

    if compaction == "normal":
        entity._truncate_message_history = AsyncMock(side_effect=reduce_old_history)
    elif compaction == "failed":
        entity._reduce_intra_turn_history = AsyncMock(return_value=False)

    async def execute(hass, config, arguments, *args):
        sample = arguments["sample"]
        result = _mcp_result(
            str(sample), "image" if sample < 5 else "audio" if sample == 5 else "text"
        )
        if sample < 5:
            result["content"][0]["text"] += "padding " * 100
        return result

    batches = [
        ([0, 1, 2, 3, 4], {}),
        ([5], {"note": "argument" * 1000}),
        ([6], {}),
        ([], {}),
    ]
    requests = []

    async def complete(*args, **kwargs):
        requests.append(deepcopy(kwargs["messages"]))
        calls, arguments = batches.pop(0)
        return _provider_stream(calls, "reused", arguments=arguments)

    observed_bindings = []

    def convert(*args, **kwargs):
        observed_bindings.append(set(args[3]))
        return _convert_content_to_param(*args, **kwargs)

    tool = {
        "spec": {"name": "mcp", "parameters": {"type": "object"}},
        "function": {"type": "mcp"},
    }
    with (
        patch(
            "custom_components.extended_openai_conversation.entity.async_create_chat_completion",
            side_effect=complete,
        ),
        patch(
            "custom_components.extended_openai_conversation.entity.get_function",
            return_value=MagicMock(execute=AsyncMock(side_effect=execute)),
        ),
        patch(
            "custom_components.extended_openai_conversation.entity._convert_content_to_param",
            side_effect=convert,
        ),
    ):
        if compaction == "failed":
            with pytest.raises(
                HomeAssistantError, match="exceed the configured context threshold"
            ):
                await entity._async_handle_chat_log(
                    chat_log, [tool], [], mcp_context=MCPAgentContext()
                )
        else:
            await entity._async_handle_chat_log(
                chat_log, [tool], [], mcp_context=MCPAgentContext()
            )

    assert observed_bindings[0] == set()
    assert len(observed_bindings[1]) == 5
    assert len(observed_bindings[2]) == 6
    if compaction == "failed":
        assert len(observed_bindings) == 3  # No pruning or rebuild on failure.
        return
    calls = [
        call
        for content in chat_log.content
        if isinstance(content, conversation.AssistantContent)
        for call in content.tool_calls or []
    ]
    retained_id = next(call.id for call in calls if call.tool_args["sample"] == 5)
    assert all(keys == {retained_id} for keys in observed_bindings[3:])
    assert all(call.id != "reused" for call in calls)  # Still reserved after removal.
    assert (
        _native_parts(requests[-1])
        == _extract_mcp_media_content(_mcp_result("5", "audio"))[1]
    )
