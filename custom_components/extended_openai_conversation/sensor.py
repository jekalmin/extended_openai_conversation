"""Activity sensors for conversation and AI Task agents."""

from __future__ import annotations

from typing import Any

from homeassistant.components.sensor import SensorEntity
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import ExtendedOpenAIConfigEntry
from .activity import AgentActivity
from .runtime import OpenAIServiceRuntime


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ExtendedOpenAIConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up one activity sensor per agent."""
    runtime = entry.runtime_data
    if not isinstance(runtime, OpenAIServiceRuntime):
        return
    for subentry in entry.subentries.values():
        if subentry.subentry_type not in ("conversation", "ai_task_data"):
            continue
        async_add_entities(
            [
                AgentActivitySensor(
                    subentry.subentry_id,
                    subentry.title,
                    runtime.activities.agent(subentry.subentry_id),
                )
            ],
            config_subentry_id=subentry.subentry_id,
        )


class AgentActivitySensor(SensorEntity):
    """Expose an agent's live activity without recording conversation data."""

    _attr_has_entity_name = True
    _attr_name = "Activity"
    _unrecorded_attributes = frozenset({"active_conversations", "turn_history"})

    def __init__(self, subentry_id: str, title: str, activity: AgentActivity) -> None:
        """Initialize the activity sensor."""
        self._attr_unique_id = f"{subentry_id}_activity"
        self._attr_device_info = {
            "identifiers": {("extended_openai_conversation", subentry_id)},
            "name": title,
        }
        self._activity = activity

    async def async_added_to_hass(self) -> None:
        """Subscribe to updates."""
        await super().async_added_to_hass()
        self._activity.listeners.add(self.async_write_ha_state)
        self.async_on_remove(
            lambda: self._activity.listeners.discard(self.async_write_ha_state)
        )

    @property
    def native_value(self) -> str:
        """Return idle or the current activity, or active for concurrent turns."""
        turns = self._activity.conversations.values()
        activities = {turn.activity for turn in turns}
        return (
            next(iter(activities))
            if len(activities) == 1
            else "active"
            if activities
            else self._activity.last_state
        )

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return live activity keyed by conversation ID."""
        return {
            "turn_history": list(self._activity.history),
            "active_conversations": {
                conversation_id: {
                    "activity": turn.activity,
                    "function": turn.function,
                    "reasoning": turn.reasoning,
                }
                for conversation_id, turn in self._activity.conversations.items()
            },
        }
