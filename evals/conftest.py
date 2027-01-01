"""Real model, real Home Assistant: run only on demand, because it costs tokens."""

from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
import os
import socket
from typing import Any
from unittest.mock import patch

from openai.resources.chat.completions import AsyncCompletions
import pytest
from pytest_homeassistant import plugins
import pytest_socket

from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component

# The integration tests' Home Assistant, with the model left real.
from tests.integration.conftest import ha, hass, setup_agent  # noqa: F401

MODEL = os.environ.get("EVAL_MODEL") or "gpt-4o-mini"
RUNS = int(os.environ.get("EVAL_RUNS") or 5)
BOOLEANS = {"desk_lamp": "Desk Lamp", "floor_fan": "Floor Fan"}
NUMBERS = {
    "desk_lamp_brightness": ("Desk Lamp Brightness", 80),
    "thermostat": ("Thermostat", 30),
}


@dataclass
class Record:
    """What the model did in one run."""

    tool_calls: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


RESULTS: list[tuple[str, bool, Record]] = []


def pytest_configure(config: pytest.Config) -> None:
    """Stop before any run when there is no key."""
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.exit("Set OPENAI_API_KEY to run the evals.", returncode=1)


@pytest.fixture
def api_key() -> str:
    """Use the real key."""
    return os.environ["OPENAI_API_KEY"]


@pytest.fixture
def record(monkeypatch: pytest.MonkeyPatch) -> Record:
    """Watch the real model's answers for tool calls and token usage."""
    seen = Record()
    original = AsyncCompletions.create

    async def create(self: AsyncCompletions, **kwargs: Any) -> AsyncGenerator:
        # Read to the end here: the integration stops at the finish reason, before
        # the chunk that carries the token usage.
        chunks = [chunk async for chunk in await original(self, **kwargs)]
        for chunk in chunks:
            if chunk.usage:
                seen.input_tokens += chunk.usage.prompt_tokens
                seen.output_tokens += chunk.usage.completion_tokens
            for choice in chunk.choices:
                for call in choice.delta.tool_calls or []:
                    if call.function and call.function.name:
                        seen.tool_calls.append(call.function.name)

        async def replay() -> AsyncGenerator:
            for chunk in chunks:
                yield chunk

        return replay()

    # The test harness blocks connections and name lookups beyond this machine.
    pytest_socket._remove_restrictions()
    monkeypatch.setattr(socket, "getaddrinfo", plugins._real_getaddrinfo)
    with patch.object(AsyncCompletions, "create", create):
        yield seen


@pytest.fixture
async def devices(ha: HomeAssistant) -> list[str]:  # noqa: F811
    """Create the devices the scenarios talk about."""
    assert await async_setup_component(
        ha,
        "input_boolean",
        {"input_boolean": {key: {"name": name} for key, name in BOOLEANS.items()}},
    )
    assert await async_setup_component(
        ha,
        "input_number",
        {
            "input_number": {
                key: {"name": name, "min": 0, "max": maximum, "initial": 0}
                for key, (name, maximum) in NUMBERS.items()
            }
        },
    )
    return [
        *(f"input_boolean.{key}" for key in BOOLEANS),
        *(f"input_number.{key}" for key in NUMBERS),
    ]


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Report the pass rate and token cost of each scenario."""
    if not RESULTS:
        return
    terminalreporter.section(f"eval: {MODEL}")
    totals = [0, 0]
    for scenario in dict.fromkeys(name for name, _, _ in RESULTS):
        runs = [(ok, rec) for name, ok, rec in RESULTS if name == scenario]
        tokens_in = sum(rec.input_tokens for _, rec in runs)
        tokens_out = sum(rec.output_tokens for _, rec in runs)
        totals[0] += tokens_in
        totals[1] += tokens_out
        terminalreporter.write_line(
            f"{scenario:32} {sum(ok for ok, _ in runs)}/{len(runs)} passed"
            f"  tokens per run: {tokens_in // len(runs)} in,"
            f" {tokens_out // len(runs)} out"
        )
    terminalreporter.write_line(f"total tokens: {totals[0]} in, {totals[1]} out")
