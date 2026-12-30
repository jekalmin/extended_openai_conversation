"""Track the live activities of an agent's conversation turns."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from homeassistant.exceptions import HomeAssistantError


@dataclass
class ActiveTurn:
    """A single currently running turn."""

    task: asyncio.Task[Any]
    activity: str = "thinking"
    function: str | None = None
    reasoning: str = ""


@dataclass
class AgentActivity:
    """Current turns belonging to one agent."""

    entity_id: str | None = None
    conversations: dict[str, ActiveTurn] = field(default_factory=dict)
    history: list[dict[str, str]] = field(default_factory=list)
    last_state: str = "idle"
    listeners: set[Callable[[], None]] = field(default_factory=set)

    def notify(self) -> None:
        """Notify observers that activity changed."""
        for listener in tuple(self.listeners):
            listener()

    def cancel(self, conversation_id: str) -> None:
        """Cancel one turn unless it is compacting."""
        turn = self.conversations.get(conversation_id)
        if turn is None or turn.task.done():
            raise HomeAssistantError("No active turn for this conversation")
        if turn.activity == "compacting":
            raise HomeAssistantError(
                "Cannot cancel while the conversation is compacting"
            )
        turn.task.cancel()


@dataclass
class ActivityRegistry:
    """Activity for all agents on an endpoint."""

    agents: dict[str, AgentActivity] = field(default_factory=dict)

    def agent(self, subentry_id: str) -> AgentActivity:
        """Return an agent's shared activity record."""
        return self.agents.setdefault(subentry_id, AgentActivity())
