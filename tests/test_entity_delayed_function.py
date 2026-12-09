"""Tests for the delayed function config."""

from datetime import timedelta
from unittest.mock import MagicMock

import pytest

from custom_components.extended_openai_conversation.entity import (
    ExtendedOpenAIBaseLLMEntity,
)
from custom_components.extended_openai_conversation.exceptions import InvalidFunction


def test_delayed_function_config_validates_delay() -> None:
    """The generated delay step is schema-validated like a configured script."""
    function_config = {"type": "native", "name": "execute_service"}

    delayed = ExtendedOpenAIBaseLLMEntity.get_delayed_function_config(
        MagicMock(),
        function_config,
        {"delay": {"hours": 0, "minutes": 1, "seconds": 30}},
    )

    assert delayed["type"] == "composite"
    delay_function, delayed_function = delayed["sequence"]
    assert delay_function["type"] == "script"
    assert delay_function["sequence"] == [{"delay": timedelta(minutes=1, seconds=30)}]
    assert delayed_function is function_config


def test_delayed_function_config_invalid_delay() -> None:
    """A delay which is not a time period is rejected before scheduling."""
    with pytest.raises(InvalidFunction):
        ExtendedOpenAIBaseLLMEntity.get_delayed_function_config(
            MagicMock(),
            {"type": "native", "name": "execute_service"},
            {"delay": {"fortnights": 1}},
        )
