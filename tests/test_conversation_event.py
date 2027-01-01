"""Tests for the conversation finished event."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta

from custom_components.extended_openai_conversation.const import (
    EVENT_CONVERSATION_FINISHED,
)
from custom_components.extended_openai_conversation.conversation import (
    ExtendedOpenAIAgentEntity,
)
from homeassistant.components import conversation
from homeassistant.core import Context


async def _stream(*chunks: ChatCompletionChunk):
    for chunk in chunks:
        yield chunk


def _chunk(content: str | None, finish_reason: str | None = None):
    return ChatCompletionChunk(
        id="chunk-1",
        created=0,
        model="gpt-test",
        object="chat.completion.chunk",
        choices=[
            Choice(
                index=0,
                delta=ChoiceDelta(content=content),
                finish_reason=finish_reason,
            )
        ],
    )


async def test_finished_event_excludes_system_message(hass: MagicMock) -> None:
    """The finished event carries the dialogue but not the system prompt."""
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        return_value=_stream(_chunk("Hello there"), _chunk(None, "stop"))
    )
    entry = SimpleNamespace(runtime_data=client)
    subentry = MagicMock()
    subentry.subentry_id = "sub-1"
    subentry.title = "Test agent"
    subentry.data = {"prompt": "System prompt for {{ ha_name }}"}

    agent = ExtendedOpenAIAgentEntity(entry, subentry)
    agent.hass = hass
    agent.entity_id = "conversation.test_agent"
    agent.skill_manager = MagicMock()
    agent.skill_manager.get_all_skills.return_value = []
    hass.config.location_name = "Home"
    # Newer Home Assistant reads the delta stream in a task of its own.
    hass.async_create_task = lambda coro, *args, **kwargs: asyncio.create_task(coro)

    user_input = conversation.ConversationInput(
        text="Hi",
        context=Context(),
        conversation_id="conv-1",
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id="conversation.test_agent",
    )
    chat_log = conversation.ChatLog(hass, "conv-1")
    chat_log.async_add_user_content(conversation.UserContent(content="Hi"))

    result = await agent._async_handle_message(user_input, chat_log)

    assert result.response.speech["plain"]["speech"] == "Hello there"
    hass.bus.async_fire.assert_called_once()
    event_type, event_data = hass.bus.async_fire.call_args.args
    assert event_type == EVENT_CONVERSATION_FINISHED
    roles = [message["role"] for message in event_data["messages"]]
    assert roles == ["user", "assistant"]
    assert event_data["messages"][0]["content"] == "Hi"
    assert event_data["messages"][1]["content"] == "Hello there"
