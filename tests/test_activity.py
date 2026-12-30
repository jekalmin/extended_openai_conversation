"""Tests for per-agent turn activity and cancellation."""

import asyncio
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.extended_openai_conversation.activity import (
    ActiveTurn,
    AgentActivity,
)
from custom_components.extended_openai_conversation.ai_task import (
    ExtendedOpenAITaskEntity,
)
from custom_components.extended_openai_conversation.conversation import (
    ExtendedOpenAIAgentEntity,
)
from custom_components.extended_openai_conversation.entity import (
    ExtendedOpenAIBaseLLMEntity,
)
from custom_components.extended_openai_conversation.runtime import OpenAIServiceRuntime
from custom_components.extended_openai_conversation.sensor import AgentActivitySensor
from custom_components.extended_openai_conversation.services import async_setup_services
from homeassistant.exceptions import HomeAssistantError


async def test_cancel_targets_only_one_conversation():
    """Cancelling one conversation does not affect another."""
    first = asyncio.create_task(asyncio.Event().wait())
    second = asyncio.create_task(asyncio.Event().wait())
    activity = AgentActivity(
        conversations={"first": ActiveTurn(first), "second": ActiveTurn(second)}
    )
    activity.cancel("first")
    await asyncio.gather(first, return_exceptions=True)
    assert first.cancelled()
    assert not second.done()
    second.cancel()
    await asyncio.gather(second, return_exceptions=True)


async def test_cannot_cancel_compacting_conversation():
    """Compaction cannot be interrupted via the cancellation action."""
    task = asyncio.create_task(asyncio.Event().wait())
    activity = AgentActivity(
        conversations={"first": ActiveTurn(task, activity="compacting")}
    )
    with pytest.raises(HomeAssistantError, match="compacting"):
        activity.cancel("first")
    assert not task.done()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def test_sensor_exposes_unrecorded_active_conversations():
    """The sensor separates concurrent conversations and does not record details."""
    task = asyncio.current_task()
    assert task is not None
    activity = AgentActivity(
        conversations={"first": ActiveTurn(task, activity="thinking", reasoning="test")}
    )
    sensor = AgentActivitySensor("agent", "Agent", activity)
    assert sensor.native_value == "thinking"
    assert (
        sensor.extra_state_attributes["active_conversations"]["first"]["reasoning"]
        == "test"
    )
    assert "active_conversations" in sensor._unrecorded_attributes


async def test_action_cancels_only_requested_agent_turn(hass):
    """The registered action locates the right agent and conversation."""
    runtime = OpenAIServiceRuntime(client=MagicMock())
    entry = MagicMock(runtime_data=runtime)
    subentry = MagicMock(subentry_id="agent", data={})
    entity = ExtendedOpenAIBaseLLMEntity(entry, subentry)
    entity.entity_id = "conversation.test"
    ready = asyncio.Event()

    async def wait_for_cancel(*args, **kwargs):
        ready.set()
        await asyncio.Event().wait()

    entity._async_handle_chat_log_impl = AsyncMock(side_effect=wait_for_cancel)
    chat = MagicMock(conversation_id="conversation-1")
    task = asyncio.create_task(entity._async_handle_chat_log(chat, [], []))
    await ready.wait()
    hass.config_entries.async_entries.return_value = [entry]
    await async_setup_services(hass, {})
    handlers = {
        call.args[1]: call.args[2]
        for call in hass.services.async_register.call_args_list
    }
    await handlers["cancel_turn"](
        MagicMock(
            data={"agent_id": "conversation.test", "conversation_id": "conversation-1"}
        )
    )
    await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()
    assert not runtime.activities.agent("agent").conversations
    assert runtime.activities.agent("agent").history[-1]["outcome"] == "cancelled"


async def test_turn_history_is_bounded_per_agent():
    """Completed reasoning is retained only up to the configured turn count."""
    runtime = OpenAIServiceRuntime(client=MagicMock())
    entry = MagicMock(runtime_data=runtime)
    subentry = MagicMock(subentry_id="agent", data={"activity_history_turns": 1})
    entity = ExtendedOpenAIBaseLLMEntity(entry, subentry)
    entity.entity_id = "conversation.test"

    async def complete(*args, **kwargs):
        entity._set_current_activity("thinking", reasoning="some reasoning")

    entity._async_handle_chat_log_impl = AsyncMock(side_effect=complete)
    await entity._async_handle_chat_log(MagicMock(conversation_id="first"), [], [])
    await entity._async_handle_chat_log(MagicMock(conversation_id="second"), [], [])
    activity = runtime.activities.agent("agent")
    assert activity.history == [
        {
            "conversation_id": "second",
            "outcome": "completed",
            "reasoning": "some reasoning",
        }
    ]
    assert "turn_history" in AgentActivitySensor._unrecorded_attributes


async def test_failed_turn_sets_error_and_cleans_up():
    """A failed turn reports an error without remaining active."""
    runtime = OpenAIServiceRuntime(client=MagicMock())
    entity = ExtendedOpenAIBaseLLMEntity(
        MagicMock(runtime_data=runtime), MagicMock(subentry_id="agent", data={})
    )
    entity.entity_id = "conversation.test"
    entity._async_handle_chat_log_impl = AsyncMock(side_effect=ValueError("failed"))
    with pytest.raises(ValueError, match="failed"):
        await entity._async_handle_chat_log(MagicMock(conversation_id="first"), [], [])
    activity = runtime.activities.agent("agent")
    assert activity.last_state == "error"
    assert not activity.conversations
    assert activity.history[-1]["outcome"] == "error"


@pytest.mark.parametrize(
    "field", ["reasoning_content", "reasoning", "thinking_content"]
)
async def test_streaming_reasoning_is_recorded_for_current_turn(field):
    """Provider reasoning is exposed for the current turn as it streams."""
    runtime = OpenAIServiceRuntime(client=MagicMock())
    entity = ExtendedOpenAIBaseLLMEntity(
        MagicMock(runtime_data=runtime), MagicMock(subentry_id="agent", data={})
    )
    entity.entity_id = "conversation.test"
    task = asyncio.current_task()
    assert task is not None
    activity = runtime.activities.agent("agent")
    activity.conversations["first"] = ActiveTurn(task)

    async def stream():
        delta = MagicMock(
            content=None,
            tool_calls=None,
            reasoning_content=None,
            reasoning=None,
            thinking_content=None,
        )
        setattr(delta, field, "thinking")
        yield MagicMock(choices=[MagicMock(delta=delta, finish_reason="stop")])

    stream_result = entity._transform_stream(MagicMock(content=[]), stream())
    assert [part async for part in stream_result] == [{"role": "assistant"}]
    assert activity.conversations["first"].reasoning == "thinking"


async def test_cancellation_during_conversation_preparation(hass):
    """The action can cancel the turn before the model request starts."""
    runtime = OpenAIServiceRuntime(client=MagicMock())
    entry = MagicMock(runtime_data=runtime)
    entity = ExtendedOpenAIAgentEntity(entry, MagicMock(subentry_id="agent", data={}))
    entity.entity_id = "conversation.test"
    entity.hass = hass
    entity._get_exposed_entities = MagicMock(return_value=[])
    entity._get_function_tools = MagicMock(return_value=[])
    started = asyncio.Event()

    async def prepare(*args):
        started.set()
        await asyncio.Event().wait()

    entity._async_get_mcp_agent_context = AsyncMock(side_effect=prepare)
    chat = MagicMock(
        conversation_id="conversation-1", content=[MagicMock(), MagicMock()]
    )
    user_input = MagicMock(conversation_id="conversation-1")

    @contextmanager
    def session(*args):
        yield MagicMock()

    @contextmanager
    def chat_log(*args):
        yield chat

    with (
        patch(
            "custom_components.extended_openai_conversation.conversation.async_get_chat_session",
            side_effect=session,
        ),
        patch(
            "custom_components.extended_openai_conversation.conversation.async_get_chat_log",
            side_effect=chat_log,
        ),
    ):
        task = asyncio.create_task(entity._async_process_turn(user_input))
        await started.wait()
        activity = runtime.activities.agent("agent")
        assert activity.conversations["conversation-1"].activity == "thinking"
        activity.cancel("conversation-1")
        await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()
    assert activity.history[-1]["outcome"] == "cancelled"
    assert not activity.conversations
    assert len(chat.content) == 1


async def test_task_response_validation_failure_is_recorded():
    """AI Task activity covers validation after the model call too."""
    runtime = OpenAIServiceRuntime(client=MagicMock())
    entity = ExtendedOpenAITaskEntity(
        MagicMock(runtime_data=runtime), MagicMock(subentry_id="agent", data={})
    )
    entity.entity_id = "ai_task.test"
    entity._async_handle_chat_log = AsyncMock()
    chat = MagicMock(conversation_id="task-1", content=[MagicMock()])
    with pytest.raises(HomeAssistantError, match="Last content"):
        await entity._async_generate_data(MagicMock(name="task", structure=None), chat)
    activity = runtime.activities.agent("agent")
    assert activity.last_state == "error"
    assert activity.history[-1]["outcome"] == "error"


async def test_nested_tracking_retains_one_turn_and_reports_handled_error():
    """Nested model calls do not end the outer turn or hide handled errors."""
    runtime = OpenAIServiceRuntime(client=MagicMock())
    entity = ExtendedOpenAIBaseLLMEntity(
        MagicMock(runtime_data=runtime), MagicMock(subentry_id="agent", data={})
    )
    entity.entity_id = "conversation.test"
    chat = MagicMock(conversation_id="conversation-1")
    entity._async_handle_chat_log_impl = AsyncMock()
    activity = runtime.activities.agent("agent")
    with entity._track_turn(chat):
        await entity._async_handle_chat_log(chat, [], [])
        assert "conversation-1" in activity.conversations
        assert not activity.history
        entity._set_current_activity("error")
    assert not activity.conversations
    assert activity.last_state == "error"
    assert len(activity.history) == 1
    assert activity.history[0]["outcome"] == "error"
