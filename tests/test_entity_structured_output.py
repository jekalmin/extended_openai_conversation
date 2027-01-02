"""Tests for structured output schema formatting across Home Assistant versions."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import probatio
import voluptuous as vol

from custom_components.extended_openai_conversation import entity
from custom_components.extended_openai_conversation.entity import (
    _format_structured_output,
)


class _FakeTextSelector:
    """Minimal stand-in for a callable Home Assistant selector."""

    def __call__(self, value: Any) -> Any:
        """Validate a string value."""
        return str(value)


def _probatio_selector_serializer(val: Any) -> Any:
    """Serializer returning probatio.UNSUPPORTED for non-selector nodes."""
    if isinstance(val, _FakeTextSelector):
        return {"type": "string"}
    return probatio.UNSUPPORTED


def test_format_structured_output_probatio_schema() -> None:
    """Probatio schemas (HA 2026.10+) convert cleanly via probatio.to_openapi."""
    schema = probatio.Schema(
        {
            probatio.Required("name"): _FakeTextSelector(),
            probatio.Optional("description"): _FakeTextSelector(),
        }
    )
    llm_api = MagicMock()
    llm_api.custom_serializer = _probatio_selector_serializer

    result = _format_structured_output(schema, llm_api)

    assert result["type"] == "object"
    assert result["strict"] is True
    assert result["additionalProperties"] is False
    assert set(result["required"]) == {"name", "description"}
    assert result["properties"]["name"]["type"] == "string"
    assert result["properties"]["description"]["type"] == ["string", "null"]


def test_format_structured_output_voluptuous_schema_with_probatio_serializer() -> None:
    """Voluptuous schemas work even when the serializer returns probatio.UNSUPPORTED."""
    schema = vol.Schema(
        {
            vol.Required("name"): _FakeTextSelector(),
            vol.Optional("description"): _FakeTextSelector(),
        }
    )
    llm_api = MagicMock()
    llm_api.custom_serializer = _probatio_selector_serializer

    result = _format_structured_output(schema, llm_api)

    assert result["type"] == "object"
    assert result["strict"] is True
    assert result["additionalProperties"] is False
    assert set(result["required"]) == {"name", "description"}
    assert result["properties"]["name"]["type"] == "string"
    assert result["properties"]["description"]["type"] == ["string", "null"]


def test_format_structured_output_voluptuous_fallback_without_probatio() -> None:
    """Older HA installations without probatio still use voluptuous_openapi.convert."""
    schema = vol.Schema(
        {
            vol.Required("name"): str,
            vol.Optional("count"): int,
        }
    )
    llm_api = MagicMock()
    llm_api.custom_serializer = lambda val: entity.UNSUPPORTED

    with patch.object(entity, "probatio", None):
        result = _format_structured_output(schema, llm_api)

    assert result["type"] == "object"
    assert result["strict"] is True
    assert result["additionalProperties"] is False
    assert set(result["required"]) == {"name", "count"}
    assert result["properties"]["name"]["type"] == "string"
    assert result["properties"]["count"]["type"] == ["integer", "null"]
