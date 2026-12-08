"""Script tool for Home Assistant script sequences."""

from __future__ import annotations

import logging
from typing import Any

import voluptuous as vol

from homeassistant.components.script import config as script_config
from homeassistant.core import HomeAssistant
from homeassistant.helpers import config_validation as cv, llm
from homeassistant.helpers.script import Script, async_validate_actions_config

from ..const import DOMAIN
from ..exceptions import InvalidFunction
from .base import Function

_LOGGER = logging.getLogger(__name__)


class ScriptFunction(Function):
    def __init__(self) -> None:
        """Initialize script tool."""
        super().__init__(script_config.SCRIPT_ENTITY_SCHEMA)

    async def execute(
        self,
        hass: HomeAssistant,
        function_config: dict[str, Any],
        arguments: dict[str, Any],
        llm_context: llm.LLMContext | None,
        exposed_entities: list[dict[str, Any]],
    ) -> Any:
        try:
            sequence = await async_validate_actions_config(
                hass, cv.SCRIPT_SCHEMA(function_config["sequence"])
            )
        except vol.Invalid as err:
            raise InvalidFunction("script") from err
        script = Script(
            hass,
            sequence,
            "extended_openai_conversation",
            DOMAIN,
            running_description="[extended_openai_conversation] function",
            logger=_LOGGER,
        )

        context = llm_context.context if llm_context else None
        result = await script.async_run(run_variables=arguments, context=context)
        if result is None:
            return "Success"
        return result.variables.get("_function_result", "Success")
