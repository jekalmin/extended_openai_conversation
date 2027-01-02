"""The documentation must describe what the code does.

Each test takes the list of things from the code, so adding a function type,
service or option without documenting it fails.
"""

import inspect
from pathlib import Path
import re

import pytest
import yaml

from custom_components.extended_openai_conversation import config_flow, const
from custom_components.extended_openai_conversation.functions import FUNCTIONS
from custom_components.extended_openai_conversation.functions.native import (
    NativeFunction,
)

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"
SERVICES = yaml.safe_load(
    (ROOT / "custom_components/extended_openai_conversation/services.yaml").read_text()
)

# Title of each option in docs/configuration.mdx.
OPTION_TITLES = {
    "CONF_PROMPT": "Prompt",
    "CONF_CHAT_MODEL": "Model",
    "CONF_MAX_TOKENS": "Max Tokens",
    "CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION": "Maximum Function Calls Per Conversation",
    "CONF_SKILLS": "Skills",
    "CONF_FUNCTION_TOOLS": "Functions",
    "CONF_CONTEXT_THRESHOLD": "Context Threshold",
    "CONF_CONTEXT_TRUNCATE_STRATEGY": "Context Truncate Strategy",
    "CONF_ADVANCED_OPTIONS": None,  # Described by the "Advanced Options" section
    "CONF_TOP_P": "Top P",
    "CONF_TEMPERATURE": "Temperature",
    "CONF_REASONING_EFFORT": "Reasoning Effort",
    "CONF_SERVICE_TIER": "Service Tier",
    "CONF_EXTRA_BODY": "Extra Body",
    "CONF_SHORTEN_TOOL_CALL_ID": "Shorten Tool Call ID",
}

# Options whose documented default is the value itself.
LITERAL_DEFAULTS = {
    "Model": const.DEFAULT_CHAT_MODEL,
    "Max Tokens": const.DEFAULT_MAX_TOKENS,
    "Maximum Function Calls Per Conversation": const.DEFAULT_MAX_FUNCTION_CALLS_PER_CONVERSATION,
    "Context Threshold": const.DEFAULT_CONTEXT_THRESHOLD,
    "Context Truncate Strategy": const.DEFAULT_CONTEXT_TRUNCATE_STRATEGY,
    "Top P": const.DEFAULT_TOP_P,
    "Temperature": const.DEFAULT_TEMPERATURE,
    "Reasoning Effort": const.DEFAULT_REASONING_EFFORT,
    "Service Tier": const.DEFAULT_SERVICE_TIER,
    "Shorten Tool Call ID": str(const.DEFAULT_SHORTEN_TOOL_CALL_ID).lower(),
}


def read(page: str) -> str:
    """Return a documentation page."""
    return (DOCS / f"{page}.mdx").read_text()


def accordion(title: str) -> str:
    """Return the body of an option in the configuration page."""
    match = re.search(
        rf'<Accordion title="{title}">(.*?)</Accordion>', read("configuration"), re.S
    )
    assert match, f"docs/configuration.mdx has no option titled {title!r}"
    return match[1]


def options() -> list[str]:
    """Return the options the conversation settings form offers."""
    handler = config_flow.ExtendedOpenAISubentryFlowHandler
    source = inspect.getsource(handler.openai_config_option_schema)
    source += inspect.getsource(handler.async_step_advanced)
    return re.findall(r"vol\.Optional\(\s*(CONF_\w+)", source)


@pytest.mark.parametrize("function_type", FUNCTIONS)
def test_function_type_is_documented(function_type: str) -> None:
    """Every function type has an example in the function pages."""
    pages = "".join(page.read_text() for page in (DOCS / "functions").glob("*.mdx"))

    assert re.search(rf"type: {function_type}\b", pages)


@pytest.mark.parametrize(
    "name",
    re.findall(r'name == "(\w+)"', inspect.getsource(NativeFunction.execute)),
)
def test_native_function_is_documented(name: str) -> None:
    """Every native function has its own section."""
    assert re.search(rf"^### {name}$", read("functions/native"), re.M)


@pytest.mark.parametrize("service", SERVICES)
def test_service_is_documented(service: str) -> None:
    """Every service and each of its fields is described."""
    match = re.search(rf"^## {service}$(.*?)(?=^## |\Z)", read("services"), re.S | re.M)
    assert match, f"docs/services.mdx has no section for {service}"

    fields = (SERVICES[service] or {}).get("fields", {})

    assert [field for field in fields if f"`{field}`" not in match[1]] == []


@pytest.mark.parametrize("option", options())
def test_option_is_documented(option: str) -> None:
    """Every option of the settings form is described."""
    title = OPTION_TITLES[option]
    if title:
        accordion(title)


@pytest.mark.parametrize("title", LITERAL_DEFAULTS)
def test_documented_default(title: str) -> None:
    """The documented default is the real one."""
    assert f"**Default**: `{LITERAL_DEFAULTS[title]}`" in accordion(title)


def test_documented_default_functions() -> None:
    """The listed default function tools are the real ones."""
    names = [tool["spec"]["name"] for tool in const.DEFAULT_CONF_FUNCTION_TOOLS]
    listed = re.search(r"\*\*Default\*\*: (.+)", accordion("Functions"))

    assert listed
    assert re.findall(r"`(\w+)`", listed[1]) == names
