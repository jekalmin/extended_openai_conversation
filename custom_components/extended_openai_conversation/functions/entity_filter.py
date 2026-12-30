"""Entity access filtering for function tools."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
import logging
from types import MappingProxyType
from typing import Any

import probatio as vol
import regex

from homeassistant.const import CONF_CONDITIONS
from homeassistant.core import HomeAssistant
from homeassistant.helpers import condition, config_validation as cv

from ..const import (
    CONF_ENTITY_FILTER_DENY_PATTERN,
    CONF_ENTITY_FILTER_ENTITIES,
    CONF_ENTITY_FILTER_MODE,
    CONF_ENTITY_FILTER_REGEX_TIMEOUT,
    DEFAULT_ENTITY_FILTER_REGEX_TIMEOUT,
    ENTITY_FILTER_MODE_ALLOW,
    ENTITY_FILTER_MODE_DENY,
)
from ..exceptions import EntityAccessDenied

_LOGGER = logging.getLogger(__name__)


def _positive_float(value: Any) -> float:
    """Validate a positive floating-point value."""
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise vol.Invalid("value must be a positive number")
    return float(value)


def _regex_pattern(value: Any) -> str:
    """Validate a regular expression pattern."""
    if not isinstance(value, str):
        raise vol.Invalid("value must be a string")
    if value:
        try:
            regex.compile(value)
        except regex.error as err:
            raise vol.Invalid("invalid regular expression") from err
    return value


_FILTER_MODE = vol.In((ENTITY_FILTER_MODE_DENY, ENTITY_FILTER_MODE_ALLOW))


def _conditions(value: Any) -> list[Any]:
    """Validate YAML but bind templates only when evaluating live conditions."""
    cv.CONDITIONS_SCHEMA(value)
    return list(cv.ensure_list(value))


_ENTITY_RULE_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_ENTITY_FILTER_MODE): _FILTER_MODE,
        vol.Optional(CONF_CONDITIONS, default=[]): _conditions,
    }
)


def _entity_rules(value: Any) -> dict[str, dict[str, Any]]:
    """Normalize plain IDs and single-entity mappings without ambiguous duplicates."""
    entries = {}
    # A mapping is the canonical form and can be validated again after loading.
    rules = (
        [{key: rule} for key, rule in value.items()]
        if isinstance(value, dict)
        else cv.ensure_list(value)
    )
    for entry in rules:
        if isinstance(entry, str):
            entity_id, rule = cv.entity_id(entry), _ENTITY_RULE_SCHEMA({})
        elif isinstance(entry, dict) and len(entry) == 1:
            raw_entity_id, options = next(iter(entry.items()))
            entity_id, rule = cv.entity_id(raw_entity_id), _ENTITY_RULE_SCHEMA(options)
        else:
            raise vol.Invalid(
                "each entity rule must be an entity ID or a single-entity mapping"
            )
        if entity_id in entries:
            raise vol.Invalid(f"duplicate entity rule: {entity_id}")
        entries[entity_id] = rule
    return entries


ENTITY_FILTER_SCHEMA = vol.Schema(
    {
        vol.Optional(
            CONF_ENTITY_FILTER_MODE, default=ENTITY_FILTER_MODE_DENY
        ): _FILTER_MODE,
        vol.Optional(CONF_ENTITY_FILTER_ENTITIES, default=[]): _entity_rules,
        vol.Optional(CONF_ENTITY_FILTER_DENY_PATTERN, default=""): _regex_pattern,
        vol.Optional(
            CONF_ENTITY_FILTER_REGEX_TIMEOUT,
            default=DEFAULT_ENTITY_FILTER_REGEX_TIMEOUT,
        ): _positive_float,
    }
)


def validate_entity_filter_config(value: Any) -> dict[str, Any]:
    """Validate an entity filter configuration."""
    if not isinstance(value, dict):
        raise vol.Invalid("entity_filter must be a mapping")
    return dict(ENTITY_FILTER_SCHEMA(value))


def _freeze_config(value: Any) -> Any:
    """Detach nested YAML containers and make prepared conditions read-only."""
    if isinstance(value, dict):
        return MappingProxyType(
            {key: _freeze_config(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return tuple(_freeze_config(item) for item in value)
    return value


def _condition_config(value: Any) -> Any:
    """Give HA fresh mutable containers without exposing the prepared policy."""
    if isinstance(value, Mapping):
        return {key: _condition_config(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_condition_config(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class _EntityRule:
    mode: str
    conditions: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class EntityFilter:
    """Prepared, immutable runtime policy, separate from stored YAML."""

    mode: str
    entities: Mapping[str, _EntityRule]
    deny_pattern: str
    regex_timeout: float

    @classmethod
    def from_config(cls, config: dict[str, Any] | EntityFilter) -> EntityFilter:
        """Create an entity filter from validated configuration."""
        if isinstance(config, cls):
            return config
        validated = validate_entity_filter_config(config)
        mode = validated[CONF_ENTITY_FILTER_MODE]
        return cls(
            mode=mode,
            entities=MappingProxyType(
                {
                    entity_id: _EntityRule(
                        mode=rule.get(CONF_ENTITY_FILTER_MODE, mode),
                        conditions=_freeze_config(rule[CONF_CONDITIONS]),
                    )
                    for entity_id, rule in validated[
                        CONF_ENTITY_FILTER_ENTITIES
                    ].items()
                }
            ),
            deny_pattern=validated[CONF_ENTITY_FILTER_DENY_PATTERN],
            regex_timeout=validated[CONF_ENTITY_FILTER_REGEX_TIMEOUT],
        )

    async def async_is_allowed(self, hass: HomeAssistant, entity_id: str) -> bool:
        """Evaluate a matching entity's conditions against live Home Assistant state."""
        if self.deny_pattern:
            try:
                if regex.fullmatch(
                    self.deny_pattern,
                    entity_id,
                    timeout=self.regex_timeout,
                ):
                    return False
            except TimeoutError:
                return False

        if (rule := self.entities.get(entity_id)) is None:
            return self.mode == ENTITY_FILTER_MODE_DENY

        matches = True
        if rule.conditions:
            try:
                matches = await _async_conditions_match(
                    hass, entity_id, _condition_config(rule.conditions)
                )
            except Exception:
                _LOGGER.exception(
                    "Unable to evaluate entity filter conditions for %s; denying access",
                    entity_id,
                )
                return False
        return matches if rule.mode == ENTITY_FILTER_MODE_ALLOW else not matches

    async def async_validate(
        self, hass: HomeAssistant, entity_ids: Collection[str]
    ) -> None:
        """Raise when any entity is denied by the policy."""
        denied = sorted(
            [
                entity_id
                for entity_id in set(entity_ids)
                if not await self.async_is_allowed(hass, entity_id)
            ]
        )
        if denied:
            raise EntityAccessDenied(denied)


async def _async_conditions_match(
    hass: HomeAssistant, entity_id: str, conditions: list[Any]
) -> bool:
    """Evaluate using HA semantics and release each short-lived checker."""
    config = await condition.async_validate_condition_config(
        hass, cv.CONDITION_SCHEMA({"condition": "and", CONF_CONDITIONS: conditions})
    )
    checker = await condition.async_from_config(hass, config)
    try:
        if callable(checker):
            return checker(hass, {"entity_id": entity_id}) is True
        return checker.async_check(variables={"entity_id": entity_id}) is True
    finally:
        if unload := getattr(checker, "async_unload", None):
            unload()
