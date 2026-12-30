"""Tests for the conversation platform's setup."""

import asyncio
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.extended_openai_conversation.const import (
    CONF_CANCEL_ACTIVE_CONVERSATION,
    CONF_FUNCTION_TOOLS,
    INTERNAL_FUNCTION_NAMES,
)
from custom_components.extended_openai_conversation.conversation import (
    ExtendedOpenAIAgentEntity,
    async_setup_entry,
)
from custom_components.extended_openai_conversation.exceptions import (
    FunctionNotFound,
    InvalidFunction,
)


def _mock_subentry(subentry_type: str, subentry_id: str) -> MagicMock:
    return MagicMock(
        subentry_type=subentry_type,
        subentry_id=subentry_id,
        title=f"{subentry_type} entry",
        data={},
    )


async def test_async_setup_entry_adds_entity_for_conversation_subentry(hass):
    """A conversation subentry gets an ExtendedOpenAIAgentEntity added for it."""
    conversation_subentry = _mock_subentry("conversation", "sub_conv")
    ai_task_subentry = _mock_subentry("ai_task_data", "sub_ai")
    config_entry = MagicMock()
    config_entry.subentries = {
        "sub_conv": conversation_subentry,
        "sub_ai": ai_task_subentry,
    }
    async_add_entities = MagicMock()

    await async_setup_entry(hass, config_entry, async_add_entities)

    async_add_entities.assert_called_once()
    (entities,), kwargs = async_add_entities.call_args
    assert len(entities) == 1
    assert isinstance(entities[0], ExtendedOpenAIAgentEntity)
    assert kwargs["config_subentry_id"] == "sub_conv"


async def test_async_setup_entry_supports_multiple_conversation_subentries(hass):
    """Each conversation subentry gets its own async_add_entities call."""
    config_entry = MagicMock()
    config_entry.subentries = {
        "sub_1": _mock_subentry("conversation", "sub_1"),
        "sub_2": _mock_subentry("conversation", "sub_2"),
    }
    async_add_entities = MagicMock()

    await async_setup_entry(hass, config_entry, async_add_entities)

    assert async_add_entities.call_count == 2
    subentry_ids = {
        call.kwargs["config_subentry_id"] for call in async_add_entities.call_args_list
    }
    assert subentry_ids == {"sub_1", "sub_2"}


async def test_async_setup_entry_ignores_non_conversation_subentries(hass):
    """A config entry with no conversation subentries adds nothing."""
    config_entry = MagicMock()
    config_entry.subentries = {
        "sub_ai": _mock_subentry("ai_task_data", "sub_ai"),
    }
    async_add_entities = MagicMock()

    await async_setup_entry(hass, config_entry, async_add_entities)

    async_add_entities.assert_not_called()


def test_agent_entity_supports_control_and_streaming():
    """The entity advertises CONTROL support and streaming."""
    from homeassistant.components.conversation import ConversationEntityFeature

    entity = ExtendedOpenAIAgentEntity(
        MagicMock(), _mock_subentry("conversation", "sub_1")
    )

    assert entity._attr_supported_features == ConversationEntityFeature.CONTROL
    assert entity._attr_supports_streaming is True


def test_agent_entity_supports_all_languages():
    """supported_languages returns MATCH_ALL (all languages)."""
    from homeassistant.const import MATCH_ALL

    entity = ExtendedOpenAIAgentEntity(
        MagicMock(), _mock_subentry("conversation", "sub_1")
    )

    assert entity.supported_languages == MATCH_ALL


async def test_new_turn_cancels_active_turn_for_same_conversation():
    """The newest message replaces a stuck turn in the same conversation."""
    subentry = _mock_subentry("conversation", "sub_1")
    subentry.data = {CONF_CANCEL_ACTIVE_CONVERSATION: True}
    entity = ExtendedOpenAIAgentEntity(MagicMock(), subentry)
    entity.hass = MagicMock()
    chat_log = MagicMock()
    chat_log.content = [MagicMock(role="system")]
    first_started = asyncio.Event()
    first_cancelled = asyncio.Event()
    second_result = MagicMock()

    @contextmanager
    def fake_session(_hass, conversation_id):
        yield MagicMock(conversation_id=conversation_id)

    @contextmanager
    def fake_chat_log(_hass, _session, user_input):
        chat_log.content.append(MagicMock(role="user", content=user_input.text))
        yield chat_log

    async def handle_message(user_input, _chat_log):
        if user_input.text == "first":
            first_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                first_cancelled.set()
                raise
        return second_result

    first_input = MagicMock(conversation_id="conversation-1", text="first")
    second_input = MagicMock(conversation_id="conversation-1", text="second")

    with (
        patch(
            "custom_components.extended_openai_conversation.conversation."
            "async_get_chat_session",
            side_effect=fake_session,
        ),
        patch(
            "custom_components.extended_openai_conversation.conversation."
            "async_get_chat_log",
            side_effect=fake_chat_log,
        ),
        patch.object(
            entity,
            "_async_handle_message",
            new=AsyncMock(side_effect=handle_message),
        ),
    ):
        first_task = asyncio.create_task(entity.async_process(first_input))
        await first_started.wait()
        result = await entity.async_process(second_input)

    with pytest.raises(asyncio.CancelledError):
        await first_task

    assert result is second_result
    assert first_cancelled.is_set()
    assert [content.content for content in chat_log.content[1:]] == ["second"]
    assert entity._active_conversation_tasks == {}


async def test_new_turn_does_not_cancel_when_disabled():
    """A new turn does not cancel the active turn when replacement is disabled."""
    entity = ExtendedOpenAIAgentEntity(
        MagicMock(), _mock_subentry("conversation", "sub_1")
    )
    entity.hass = MagicMock()
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    first_cancelled = False

    async def process_turn(user_input):
        nonlocal first_cancelled
        if user_input.text == "first":
            first_started.set()
            try:
                await release_first.wait()
            except asyncio.CancelledError:
                first_cancelled = True
                raise
        return user_input.text

    first_input = MagicMock(conversation_id="conversation-1", text="first")
    second_input = MagicMock(conversation_id="conversation-1", text="second")

    with patch.object(entity, "_async_process_turn", side_effect=process_turn):
        first_task = asyncio.create_task(entity.async_process(first_input))
        await first_started.wait()
        assert await entity.async_process(second_input) == "second"
        assert not first_task.done()
        release_first.set()
        assert await first_task == "first"

    assert first_cancelled is False
    assert entity._active_conversation_tasks == {}


def test_get_function_tools_returns_default_when_unconfigured():
    """With no function_tools option set, the built-in default toolset is used."""
    from custom_components.extended_openai_conversation.const import (
        DEFAULT_CONF_FUNCTION_TOOLS,
    )

    entity = ExtendedOpenAIAgentEntity(
        MagicMock(), _mock_subentry("conversation", "sub_1")
    )

    tools = entity._get_function_tools()

    assert tools[:-1] == DEFAULT_CONF_FUNCTION_TOOLS
    assert tools[-1]["spec"]["name"] == "browse_tool_result"


def test_get_function_tools_adds_mcp_for_assigned_servers():
    """Assigned MCP servers add one scoped dispatcher to the agent tools."""
    from custom_components.extended_openai_conversation.const import (
        CONF_FUNCTION_TOOLS,
        CONF_MCP_SERVERS,
    )

    subentry = _mock_subentry("conversation", "sub_1")
    subentry.data = {
        CONF_FUNCTION_TOOLS: "[]",
        CONF_MCP_SERVERS: ["weather", "home"],
    }
    entity = ExtendedOpenAIAgentEntity(MagicMock(), subentry)

    tools = entity._get_function_tools()

    assert len(tools) == 2
    assert tools[0]["spec"]["name"] == "mcp"
    assert tools[0]["function"] == {
        "type": "mcp",
        "server_ids": ["weather", "home"],
    }


@pytest.mark.parametrize("strategy", ["retrieve", "retrieve_compact"])
def test_get_function_tools_adds_recall_only_for_retrieval_agents(strategy):
    """Embedding retrieval exposes scoped context recall to the model."""
    from custom_components.extended_openai_conversation.const import (
        CONF_CONTEXT_TRUNCATE_STRATEGY,
        CONF_EMBEDDINGS,
        CONF_FUNCTION_TOOLS,
        DEFAULT_CONTEXT_RECALL_MAX_RESULTS,
        DEFAULT_CONTEXT_RECALL_MAX_TOKENS,
        DEFAULT_CONTEXT_RECALL_SNAPSHOT_TTL_TIME,
        DEFAULT_CONTEXT_RECALL_SNAPSHOT_TTL_TURNS,
        DEFAULT_EMBEDDING_CHUNK_SIZE,
    )

    subentry = _mock_subentry("conversation", "sub_1")
    subentry.data = {
        CONF_FUNCTION_TOOLS: "[]",
        CONF_CONTEXT_TRUNCATE_STRATEGY: strategy,
    }
    entry = MagicMock(entry_id="endpoint-1")
    entry.data = {CONF_EMBEDDINGS: {}}
    entity = ExtendedOpenAIAgentEntity(entry, subentry)

    tools = entity._get_function_tools()

    assert len(tools) == 3
    assert tools[0]["spec"]["name"] == "context_recall"
    assert tools[0]["function"] == {
        "type": "context_recall",
        "entry_id": "endpoint-1",
        "agent_id": "sub_1",
        "max_tokens": DEFAULT_CONTEXT_RECALL_MAX_TOKENS,
        "max_results": DEFAULT_CONTEXT_RECALL_MAX_RESULTS,
        "embedding_chunk_size": DEFAULT_EMBEDDING_CHUNK_SIZE,
        "close_match_tolerance": None,
        "snapshot_ttl_turns": DEFAULT_CONTEXT_RECALL_SNAPSHOT_TTL_TURNS,
        "snapshot_ttl_time": DEFAULT_CONTEXT_RECALL_SNAPSHOT_TTL_TIME,
        "rerank": False,
    }
    assert tools[1]["spec"]["name"] == "browse_recalled_context"
    assert tools[1]["function"] == {
        "type": "browse_recalled_context",
        "entry_id": "endpoint-1",
        "agent_id": "sub_1",
    }


def test_get_function_tools_parses_custom_yaml():
    """A custom function_tools YAML string is parsed and validated."""
    from custom_components.extended_openai_conversation.const import CONF_FUNCTION_TOOLS

    custom_yaml = """
- spec:
    name: test_function
    description: A test function
    parameters:
      type: object
      properties: {}
  function:
    type: template
    value_template: "hello"
"""
    subentry = _mock_subentry("conversation", "sub_1")
    subentry.data = {CONF_FUNCTION_TOOLS: custom_yaml}
    entity = ExtendedOpenAIAgentEntity(MagicMock(), subentry)

    tools = entity._get_function_tools()

    assert len(tools) == 2
    assert tools[0]["spec"]["name"] == "test_function"


def test_get_function_tools_unknown_function_type_raises():
    """An unrecognized function type raises FunctionNotFound."""
    from custom_components.extended_openai_conversation.const import CONF_FUNCTION_TOOLS

    custom_yaml = """
- spec:
    name: bad_function
    description: A bad function
    parameters:
      type: object
      properties: {}
  function:
    type: does_not_exist
"""
    subentry = _mock_subentry("conversation", "sub_1")
    subentry.data = {CONF_FUNCTION_TOOLS: custom_yaml}
    entity = ExtendedOpenAIAgentEntity(MagicMock(), subentry)

    with pytest.raises(FunctionNotFound):
        entity._get_function_tools()


@pytest.mark.parametrize(
    "reserved_name",
    sorted(INTERNAL_FUNCTION_NAMES),
)
def test_get_function_tools_rejects_reserved_internal_name(reserved_name):
    """A custom function cannot replace an integration-managed function."""
    custom_yaml = f"""
- spec:
    name: {reserved_name}
    description: A conflicting custom function
    parameters:
      type: object
      properties: {{}}
  function:
    type: template
    value_template: "conflict"
"""
    subentry = _mock_subentry("conversation", "sub_1")
    subentry.data = {CONF_FUNCTION_TOOLS: custom_yaml}
    entity = ExtendedOpenAIAgentEntity(MagicMock(), subentry)

    with pytest.raises(InvalidFunction, match=reserved_name):
        entity._get_function_tools()


@pytest.mark.parametrize(
    "reserved_type",
    sorted(INTERNAL_FUNCTION_NAMES),
)
def test_get_function_tools_rejects_reserved_internal_type_alias(reserved_type):
    """Renaming an internal function type cannot bypass its reservation."""
    custom_yaml = f"""
- spec:
    name: custom_internal_tool
    description: A renamed internal function
    parameters:
      type: object
      properties: {{}}
  function:
    type: {reserved_type}
"""
    subentry = _mock_subentry("conversation", "sub_1")
    subentry.data = {CONF_FUNCTION_TOOLS: custom_yaml}
    entity = ExtendedOpenAIAgentEntity(MagicMock(), subentry)

    with pytest.raises(InvalidFunction, match=reserved_type):
        entity._get_function_tools()


def test_reserved_internal_function_names_are_registered():
    """Every reserved internal function name resolves through the registry."""
    from custom_components.extended_openai_conversation.functions import FUNCTIONS

    assert FUNCTIONS.keys() >= INTERNAL_FUNCTION_NAMES


def test_build_system_prompt_renders_template_with_context(hass):
    """The system prompt template renders with ha_name/exposed_entities/etc."""
    from custom_components.extended_openai_conversation.const import CONF_PROMPT
    from custom_components.extended_openai_conversation.skills import SkillManager
    from homeassistant.helpers.template import TemplateEnvironment

    hass.config.location_name = "Test Home"
    subentry = _mock_subentry("conversation", "sub_1")
    subentry.data = {CONF_PROMPT: "You manage {{ ha_name }}."}
    entity = ExtendedOpenAIAgentEntity(MagicMock(), subentry)
    entity.hass = hass
    entity.skill_manager = MagicMock(spec=SkillManager)
    entity.skill_manager.get_all_skills.return_value = []
    hass.data["template.environment"] = TemplateEnvironment(hass)

    llm_context = MagicMock(device_id=None)
    user_input = MagicMock()

    result = entity._build_system_prompt([], llm_context, user_input)

    assert result == "You manage Test Home."


def test_build_system_prompt_renders_mcp_template_variables(hass):
    """MCP template values can be placed directly in the main system prompt."""
    from custom_components.extended_openai_conversation.const import CONF_PROMPT
    from custom_components.extended_openai_conversation.skills import SkillManager
    from homeassistant.helpers.template import TemplateEnvironment

    subentry = _mock_subentry("conversation", "sub_1")
    subentry.data = {
        CONF_PROMPT: "{{ default_mcp_prompt }}\n\n{{ permanent_mcp_tools }}"
    }
    entity = ExtendedOpenAIAgentEntity(MagicMock(), subentry)
    entity.hass = hass
    entity.skill_manager = MagicMock(spec=SkillManager)
    entity.skill_manager.get_all_skills.return_value = []
    hass.data["template.environment"] = TemplateEnvironment(hass)

    result = entity._build_system_prompt(
        [],
        MagicMock(device_id=None),
        MagicMock(),
        {
            "default_mcp_prompt": "MCP instructions",
            "permanent_mcp_tools": '{"server_id":"vault"}',
        },
    )

    assert result == 'MCP instructions\n\n{"server_id":"vault"}'


def test_build_system_prompt_uses_empty_mcp_template_defaults(hass):
    """Missing MCP content renders as empty strings rather than template errors."""
    from custom_components.extended_openai_conversation.const import CONF_PROMPT
    from custom_components.extended_openai_conversation.skills import SkillManager
    from homeassistant.helpers.template import TemplateEnvironment

    subentry = _mock_subentry("conversation", "sub_1")
    subentry.data = {
        CONF_PROMPT: "before{{ permanent_mcp_tools }}{{ default_mcp_prompt }}after"
    }
    entity = ExtendedOpenAIAgentEntity(MagicMock(), subentry)
    entity.hass = hass
    entity.skill_manager = MagicMock(spec=SkillManager)
    entity.skill_manager.get_all_skills.return_value = []
    hass.data["template.environment"] = TemplateEnvironment(hass)

    result = entity._build_system_prompt([], MagicMock(device_id=None), MagicMock())

    assert result == "beforeafter"
