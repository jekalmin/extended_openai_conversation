"""Fixtures that run the integration inside a real Home Assistant.

Only the model is faked: ``AsyncCompletions.create`` answers with the chunks a
test scripts, so no tokens are spent and no network is used.
"""

from collections.abc import AsyncGenerator, Awaitable, Callable
from copy import deepcopy
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from openai.resources.chat.completions import AsyncCompletions
from openai.types.chat import ChatCompletionChunk
import pytest
from pytest_homeassistant.common import MockConfigEntry

# The parent conftest replaces ``hass`` with a MagicMock; take the real one back.
from pytest_homeassistant.plugins import hass  # noqa: F401
import yaml

from custom_components.extended_openai_conversation.const import DOMAIN
from homeassistant.components import conversation
from homeassistant.components.homeassistant.exposed_entities import async_expose_entity
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import Context, HomeAssistant
from homeassistant.setup import async_setup_component


class FakeModel:
    """Stands in for the Chat Completions API."""

    def __init__(self) -> None:
        """Initialize with nothing scripted."""
        self.replies: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []

    def call_tool(self, name: str, arguments: dict[str, Any]) -> None:
        """Answer the next request with a tool call."""
        self.replies.append(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": f"call_{len(self.replies)}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(arguments),
                        },
                    }
                ]
            }
        )

    def say(self, text: str) -> None:
        """Answer the next request with text."""
        self.replies.append({"content": text})

    async def create(self, **kwargs: Any) -> AsyncGenerator[ChatCompletionChunk]:
        """Record the request and stream the next scripted reply."""
        self.requests.append(deepcopy(kwargs))
        delta = self.replies.pop(0)
        finish_reason = "tool_calls" if "tool_calls" in delta else "stop"

        async def stream() -> AsyncGenerator[ChatCompletionChunk]:
            for choice_delta, reason in ((delta, None), ({}, finish_reason)):
                yield ChatCompletionChunk.model_validate(
                    {
                        "id": "chunk",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "fake",
                        "choices": [
                            {
                                "index": 0,
                                "delta": choice_delta,
                                "finish_reason": reason,
                            }
                        ],
                    }
                )

        return stream()

    def tool_result(self) -> str:
        """Return what the integration sent back for the last tool call."""
        message = self.requests[-1]["messages"][-1]
        assert message["role"] == "tool", message
        return json.loads(message["content"])["result"]


@pytest.fixture
def model() -> FakeModel:
    """Fake the model for the whole test."""
    fake = FakeModel()

    async def create(_self: AsyncCompletions, **kwargs: Any) -> Any:
        return await fake.create(**kwargs)

    with patch.object(AsyncCompletions, "create", create):
        yield fake


@pytest.fixture
async def ha(
    recorder_mock: Any,
    hass: HomeAssistant,  # noqa: F811
    enable_custom_integrations: None,
    tmp_path: Path,
) -> HomeAssistant:
    """Home Assistant with an empty config directory of its own."""
    hass.config.config_dir = str(tmp_path)
    (tmp_path / "extended_openai_conversation").mkdir()
    assert await async_setup_component(hass, "homeassistant", {})
    return hass


Ask = Callable[..., Awaitable[conversation.ConversationResult]]


@pytest.fixture
def api_key() -> str:
    """Key the integration is set up with; the model behind it is faked."""
    return "sk-fake"


@pytest.fixture
async def setup_agent(ha: HomeAssistant, api_key: str) -> Callable[..., Awaitable[Ask]]:
    """Set up the integration with the given function tools."""

    async def setup(
        tools: list[dict[str, Any]] | None = None,
        expose: tuple[str, ...] = (),
        **options: Any,
    ) -> Ask:
        data: dict[str, Any] = {"chat_model": "gpt-4o-mini", **options}
        if tools is not None:
            data["functions"] = yaml.safe_dump(tools, sort_keys=False)
        entry = MockConfigEntry(
            domain=DOMAIN,
            version=2,
            data={"api_key": api_key, "skip_authentication": True},
            subentries_data=[
                ConfigSubentryData(
                    data=data,
                    subentry_type="conversation",
                    title="Test agent",
                    unique_id=None,
                )
            ],
        )
        entry.add_to_hass(ha)
        assert await ha.config_entries.async_setup(entry.entry_id)
        await ha.async_block_till_done()

        for entity_id in expose:
            async_expose_entity(ha, conversation.DOMAIN, entity_id, True)
        [agent_id] = ha.states.async_entity_ids(conversation.DOMAIN)[-1:]

        async def ask(
            text: str = "Do it", context: Context | None = None
        ) -> conversation.ConversationResult:
            result = await conversation.async_converse(
                ha, text, None, context or Context(), agent_id=agent_id
            )
            await ha.async_block_till_done()
            return result

        return ask

    return setup
