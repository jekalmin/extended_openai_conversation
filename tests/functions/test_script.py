"""Tests for ScriptFunction using yaml definitions."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import voluptuous as vol

from custom_components.extended_openai_conversation.exceptions import InvalidFunction

# Import Tools and test helpers
from custom_components.extended_openai_conversation.functions import ScriptFunction
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.script import async_validate_actions_config
from tests.helpers import prepare_function_tool_from_yaml


class TestScriptFunctionYaml:
    """Test ScriptFunction using yaml definitions."""

    @pytest.fixture
    def function(self):
        """Create ScriptFunction instance."""
        return ScriptFunction()

    async def test_execute_script_from_yaml(
        self, hass, function, exposed_entities, llm_context
    ):
        """Test script execution from yaml definition."""
        # Load function from yaml
        function_tool = prepare_function_tool_from_yaml("script_example.yaml")
        function_config = function_tool["function"]

        with patch(
            "custom_components.extended_openai_conversation.functions.script.Script"
        ) as mock_script_class:
            # Setup mock
            mock_script = AsyncMock()
            mock_result = MagicMock()
            mock_result.variables = {"_function_result": "Movie mode activated"}
            mock_script.async_run = AsyncMock(return_value=mock_result)
            mock_script_class.return_value = mock_script

            # Arguments based on yaml spec parameters (brightness_pct is optional with default 10)
            arguments = {"brightness_pct": 15}

            result = await function.execute(
                hass, function_config, arguments, llm_context, exposed_entities
            )

            assert result == "Movie mode activated"
            mock_script.async_run.assert_called_once()

    async def test_execute_script_with_defaults(
        self, hass, function, exposed_entities, llm_context
    ):
        """Test script execution with default brightness."""
        function_tool = prepare_function_tool_from_yaml("script_example.yaml")
        function_config = function_tool["function"]

        with patch(
            "custom_components.extended_openai_conversation.functions.script.Script"
        ) as mock_script_class:
            mock_script = AsyncMock()
            mock_result = MagicMock()
            mock_result.variables = {"_function_result": "Movie mode activated"}
            mock_script.async_run = AsyncMock(return_value=mock_result)
            mock_script_class.return_value = mock_script

            # No arguments, should use default brightness_pct
            arguments = {}

            result = await function.execute(
                hass, function_config, arguments, llm_context, exposed_entities
            )

            assert result == "Movie mode activated"
            mock_script.async_run.assert_called_once()

    async def test_execute_script_keeps_validated_sequence(
        self, hass, function, exposed_entities, llm_context
    ):
        """Test a schema-validated sequence is not run through the schema again."""
        function_config = function.validate_schema(
            {
                "type": "script",
                "sequence": [
                    {"variables": {"brightness": "{{ brightness_pct }}"}},
                    {"wait_template": "{{ is_state('light.living_room', 'on') }}"},
                ],
            }
        )

        with (
            patch(
                "custom_components.extended_openai_conversation.functions.script.async_validate_actions_config",
                wraps=async_validate_actions_config,
            ) as mock_validate,
            patch(
                "custom_components.extended_openai_conversation.functions.script.Script"
            ) as mock_script_class,
        ):
            mock_script_class.return_value.async_run = AsyncMock(return_value=None)

            result = await function.execute(
                hass, function_config, {}, llm_context, exposed_entities
            )

        assert result == "Success"
        mock_validate.assert_called_once_with(hass, function_config["sequence"])
        # Script gets the sequence the action validation returned
        assert mock_script_class.call_args.args[1] == function_config["sequence"]

    async def test_execute_script_invalid_action(
        self, hass, function, exposed_entities, llm_context
    ):
        """Test an action failing validation raises InvalidFunction."""
        function_config = function.validate_schema(
            {"type": "script", "sequence": [{"delay": 5}]}
        )

        with (
            patch(
                "custom_components.extended_openai_conversation.functions.script.async_validate_actions_config",
                side_effect=vol.Invalid("invalid action"),
            ),
            patch(
                "custom_components.extended_openai_conversation.functions.script.Script"
            ) as mock_script_class,
            pytest.raises(InvalidFunction),
        ):
            await function.execute(
                hass, function_config, {}, llm_context, exposed_entities
            )

        mock_script_class.assert_not_called()

    async def test_execute_script_validation_error_propagates(
        self, hass, function, exposed_entities, llm_context
    ):
        """Test a Home Assistant error from action validation is not swallowed."""
        function_config = function.validate_schema(
            {"type": "script", "sequence": [{"delay": 5}]}
        )

        with (
            patch(
                "custom_components.extended_openai_conversation.functions.script.async_validate_actions_config",
                side_effect=HomeAssistantError("Unknown device"),
            ),
            patch(
                "custom_components.extended_openai_conversation.functions.script.Script"
            ) as mock_script_class,
            pytest.raises(HomeAssistantError, match="Unknown device"),
        ):
            await function.execute(
                hass, function_config, {}, llm_context, exposed_entities
            )

        mock_script_class.assert_not_called()
