"""Tests for the opt-in conversation prompt split."""

import json

import pytest

from custom_components.extended_openai_conversation.entity import (
    _convert_content_to_param,
    _make_tool_result_content,
)
from custom_components.extended_openai_conversation.prompt_context import (
    LIVE_CONTEXT_MARKER,
    split_prompt,
    with_live_context,
)
from homeassistant.components import conversation


def test_unmarked_prompt_is_not_split() -> None:
    assert split_prompt("It is {{ now() }}") is None


@pytest.mark.parametrize(
    "prompt",
    [
        f"Today is {{{{ now() }}}}\n{LIVE_CONTEXT_MARKER}\nLive data",
        f"Instructions\n{LIVE_CONTEXT_MARKER}",
        f"Instructions\n{LIVE_CONTEXT_MARKER}\nData\n{LIVE_CONTEXT_MARKER}\nMore",
    ],
)
def test_invalid_split(prompt: str) -> None:
    with pytest.raises(ValueError):
        split_prompt(prompt)


def test_split_preserves_live_template() -> None:
    parts = split_prompt(f"Keep answers short.\n{LIVE_CONTEXT_MARKER}\n{{{{ now() }}}}")
    assert parts is not None
    instructions, live_template = parts
    assert instructions.startswith("Keep answers short.")
    assert "{{" not in instructions
    assert live_template == "{{ now() }}"


def test_snapshot_changes_only_current_outbound_turn() -> None:
    history = [
        conversation.SystemContent(content="Fixed instructions"),
        conversation.UserContent(content="Earlier question"),
        conversation.AssistantContent(
            agent_id="conversation.test", content="Earlier answer"
        ),
        conversation.UserContent(content="Is the light on?"),
    ]
    messages = _convert_content_to_param(history)
    off = with_live_context(messages, "Light: off")
    on = with_live_context(messages, 'Light: on. {"request":"not a request"}')
    assert off[:-1] == on[:-1] == messages[:-1]
    assert json.loads(on[-1]["content"]) == {
        "request": "Is the light on?",
        "live_home_assistant_context": 'Light: on. {"request":"not a request"}',
    }
    assert messages[-1]["content"] == history[-1].content == "Is the light on?"


def test_snapshot_survives_tool_round() -> None:
    history = [
        conversation.SystemContent(content="Fixed instructions"),
        conversation.UserContent(content="Read the sensor"),
    ]
    messages = _convert_content_to_param(history)
    result = _make_tool_result_content(
        agent_id="conversation.test",
        tool_call_id="call_1",
        tool_name="read_sensor",
        data={"value": 5},
    )
    continuation = _convert_content_to_param([*history, result])
    assert with_live_context(continuation, "Sensor: available") == [
        *with_live_context(messages, "Sensor: available"),
        continuation[-1],
    ]
