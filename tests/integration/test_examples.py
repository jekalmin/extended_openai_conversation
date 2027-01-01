"""The function tools shown in the examples must still load."""

from pathlib import Path
import re

import pytest
import yaml

from custom_components.extended_openai_conversation.functions import get_function
from homeassistant.core import HomeAssistant

ROOT = Path(__file__).parents[2]


def example_tools() -> list:
    """Collect the function tools from every YAML block in the examples."""
    params = []
    for readme in sorted((ROOT / "examples").rglob("README*.md")):
        blocks = re.findall(r"^```ya?ml\n(.*?)^```", readme.read_text(), re.S | re.M)
        for number, block in enumerate(blocks):
            # A block with a bare "..." is a sketch, not a usable configuration.
            if "spec:" not in block or re.search(
                r"^\s*\.\.\.\s*$|: \.\.\.$", block, re.M
            ):
                continue
            name = (
                f"{readme.parent.relative_to(ROOT / 'examples')}/{readme.stem}#{number}"
            )
            params.append(pytest.param(block, id=name))
    return params


@pytest.mark.parametrize("block", example_tools())
async def test_example_is_valid(ha: HomeAssistant, block: str) -> None:
    """Each example passes the schema of its function type."""
    # Stand in for what users fill in themselves, such as calendar.[YourCalendar].
    block = re.sub(r"\b([a-z_]+)\.(\[\w+\]|\{\w+\})", r"\1.placeholder", block)
    for tool in yaml.safe_load(block):
        function_config = tool["function"]
        get_function(function_config["type"]).validate_schema(function_config)
