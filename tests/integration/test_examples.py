"""The function tools shown in the examples and docs must still load."""

from pathlib import Path
import re
import textwrap

import pytest
import yaml

from custom_components.extended_openai_conversation.functions import get_function
from homeassistant.core import HomeAssistant

ROOT = Path(__file__).parents[2]


def example_tools() -> list:
    """Collect the function tools from every YAML block in examples and docs."""
    pages = sorted(
        [*(ROOT / "examples").rglob("README*.md"), *(ROOT / "docs").rglob("*.mdx")]
    )
    params = []
    for page in pages:
        # Blocks inside Mintlify components are indented along with their fence.
        blocks = re.findall(
            r"^([ \t]*)```ya?ml[^\n]*\n(.*?)^\1```", page.read_text(), re.S | re.M
        )
        for number, (_, indented) in enumerate(blocks):
            block = textwrap.dedent(indented)
            # A block with a bare "..." is a sketch, not a usable configuration.
            if "spec:" not in block or re.search(
                r"^\s*\.\.\.\s*$|: \.\.\.$", block, re.M
            ):
                continue
            params.append(pytest.param(block, id=f"{page.relative_to(ROOT)}#{number}"))
    return params


@pytest.mark.parametrize("block", example_tools())
async def test_example_is_valid(ha: HomeAssistant, block: str) -> None:
    """Each example passes the schema of its function type."""
    # Stand in for what users fill in themselves, such as calendar.[YourCalendar].
    block = re.sub(r"\b([a-z_]+)\.(\[\w+\]|\{\w+\})", r"\1.placeholder", block)
    for tool in yaml.safe_load(block):
        function_config = tool["function"]
        get_function(function_config["type"]).validate_schema(function_config)
