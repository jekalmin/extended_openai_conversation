"""Tools for Extended OpenAI Conversation."""

from __future__ import annotations

from ..const import (
    BROWSE_RECALLED_CONTEXT_FUNCTION_NAME,
    BROWSE_TOOL_RESULT_FUNCTION_NAME,
    CONTEXT_RECALL_FUNCTION_NAME,
    CONTEXT_SEARCH_FUNCTION_NAME,
    MCP_FUNCTION_NAME,
)
from ..exceptions import FunctionNotFound
from .base import Function
from .bash import BashFunction
from .composite import CompositeFunction
from .context_recall import (
    BrowseRecalledContextFunction,
    ContextRecallFunction,
    ContextSearchFunction,
)
from .file import EditFileFunction, ReadFileFunction, WriteFileFunction
from .mcp import MCPFunction
from .native import NativeFunction
from .script import ScriptFunction
from .sqlite import SqliteFunction
from .template import TemplateFunction
from .tool_result import BrowseToolResultFunction
from .web import RestFunction, ScrapeFunction

__all__ = [
    "BashFunction",
    "BrowseRecalledContextFunction",
    "BrowseToolResultFunction",
    "CompositeFunction",
    "ContextRecallFunction",
    "ContextSearchFunction",
    "EditFileFunction",
    "Function",
    "MCPFunction",
    "NativeFunction",
    "ReadFileFunction",
    "RestFunction",
    "ScrapeFunction",
    "ScriptFunction",
    "SqliteFunction",
    "TemplateFunction",
    "WriteFileFunction",
    "get_function",
]

FUNCTIONS: dict[str, Function] = {
    "native": NativeFunction(),
    "script": ScriptFunction(),
    "template": TemplateFunction(),
    "rest": RestFunction(),
    "scrape": ScrapeFunction(),
    "composite": CompositeFunction(),
    "sqlite": SqliteFunction(),
    "bash": BashFunction(),
    "read_file": ReadFileFunction(),
    "write_file": WriteFileFunction(),
    "edit_file": EditFileFunction(),
    MCP_FUNCTION_NAME: MCPFunction(),
    CONTEXT_RECALL_FUNCTION_NAME: ContextRecallFunction(),
    CONTEXT_SEARCH_FUNCTION_NAME: ContextSearchFunction(),
    BROWSE_RECALLED_CONTEXT_FUNCTION_NAME: BrowseRecalledContextFunction(),
    BROWSE_TOOL_RESULT_FUNCTION_NAME: BrowseToolResultFunction(),
}


def get_function(function_type: str) -> Function:
    """Get function by function_config."""
    function = FUNCTIONS.get(function_type)
    if function is None:
        raise FunctionNotFound(function_type)
    return function
