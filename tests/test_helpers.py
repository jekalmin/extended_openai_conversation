"""Tests for model parameter selection and unsupported-parameter fallback."""

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
from openai import AsyncOpenAI, BadRequestError
import pytest

from custom_components.extended_openai_conversation import helpers
from custom_components.extended_openai_conversation.helpers import (
    CONTEXT_COMPACTION_SUMMARY_PREFIX_TRANSLATION_KEY,
    CONTEXT_COMPACTION_TOKEN_LIMIT_TRANSLATION_KEY,
    MCP_DEFAULT_PROMPT_TRANSLATION_KEY,
    _preload_openai_chat_resources,
    async_create_chat_completion,
    async_get_context_compaction_text,
    async_get_mcp_default_prompt,
    get_authenticated_client,
    get_model_config,
)
from custom_components.extended_openai_conversation.mcp_client import DEFAULT_MCP_PROMPT

OPENAI_URL = "https://api.openai.com/v1"
OLLAMA_URL = "http://localhost:11434/v1"
AZURE_URL = "https://example.openai.azure.com"


@pytest.mark.parametrize("provider", ["openai", "azure"])
async def test_follow_redirects_uses_dedicated_client(hass, provider):
    """Redirects are enabled for the selected OpenAI client."""
    redirect_client = MagicMock(name="redirect_client")
    client_class = "AsyncAzureOpenAI" if provider == "azure" else "AsyncOpenAI"
    with (
        patch.object(
            helpers, "create_async_httpx_client", return_value=redirect_client
        ) as create,
        patch.object(helpers, "get_async_client") as shared,
        patch.object(helpers, client_class) as client,
    ):
        await helpers.get_authenticated_client(
            hass,
            "test-key",
            "https://example.com/v1",
            "2024-02-01",
            None,
            provider,
            skip_authentication=True,
            follow_redirects=True,
        )
    create.assert_called_once_with(hass, follow_redirects=True)
    shared.assert_not_called()
    assert client.call_args.kwargs["http_client"] is redirect_client


async def test_follow_redirects_disabled_reuses_shared_client(hass):
    """The default reuses Home Assistant's shared client."""
    shared_client = MagicMock(name="shared_client")
    with (
        patch.object(helpers, "create_async_httpx_client") as create,
        patch.object(helpers, "get_async_client", return_value=shared_client) as shared,
        patch.object(helpers, "AsyncOpenAI") as client,
    ):
        await helpers.get_authenticated_client(
            hass,
            "test-key",
            "https://example.com/v1",
            None,
            None,
            "openai",
            skip_authentication=True,
        )
    shared.assert_called_once_with(hass)
    create.assert_not_called()
    assert client.call_args.kwargs["http_client"] is shared_client


# Verbatim error body OpenAI returned for gpt-6.1-sol (issue #22)
MAX_TOKENS_REJECTED = {
    "error": {
        "message": "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
        "type": "invalid_request_error",
        "param": "max_tokens",
        "code": "unsupported_parameter",
    }
}

# Verbatim error body OpenAI returned for gpt-6.1-sol with tools (issue #22)
REASONING_EFFORT_WITH_TOOLS_REJECTED = {
    "error": {
        "message": "Function tools with reasoning_effort are not supported for gpt-6.1-sol in /v1/chat/completions. To use function tools, use /v1/responses or set reasoning_effort to 'none'.",
        "type": "invalid_request_error",
        "param": "reasoning_effort",
        "code": None,
    }
}

TOOLS = [{"type": "function", "function": {"name": "f"}}]


@pytest.mark.parametrize(
    ("translations", "expected"),
    [
        (
            {MCP_DEFAULT_PROMPT_TRANSLATION_KEY: "Localized MCP prompt"},
            "Localized MCP prompt",
        ),
        ({}, DEFAULT_MCP_PROMPT),
    ],
)
async def test_get_mcp_default_prompt_uses_translation_with_english_fallback(
    translations: dict[str, str], expected: str
):
    """Model guidance uses the requested language with a safe fallback."""
    hass = MagicMock()
    with patch(
        "custom_components.extended_openai_conversation.helpers.async_get_translations",
        new=AsyncMock(return_value=translations),
    ) as get_translations:
        result = await async_get_mcp_default_prompt(hass, "fr")

    assert result == expected
    get_translations.assert_awaited_once_with(
        hass,
        "fr",
        "config",
        integrations={"extended_openai_conversation"},
    )


async def test_get_context_compaction_text_localizes_and_formats_runtime_text():
    """Compaction runtime text uses the request language and token budget."""
    hass = MagicMock()
    translations = {
        CONTEXT_COMPACTION_SUMMARY_PREFIX_TRANSLATION_KEY: "Résumé précédent :",
        CONTEXT_COMPACTION_TOKEN_LIMIT_TRANSLATION_KEY: (
            "Limitez le résumé à {max_summary_tokens} jetons."
        ),
    }
    with patch(
        "custom_components.extended_openai_conversation.helpers.async_get_translations",
        new=AsyncMock(return_value=translations),
    ):
        result = await async_get_context_compaction_text(hass, "fr", 250)

    assert result == (
        "Résumé précédent :",
        "Limitez le résumé à 250 jetons.",
    )


COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-6.1-sol",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }
    ],
}


def _rejection(param: str, code: str = "unsupported_parameter") -> dict:
    return {
        "error": {
            "message": f"Unsupported: '{param}'",
            "type": "invalid_request_error",
            "param": param,
            "code": code,
        }
    }


class FakeOpenAI:
    """Fake OpenAI server that rejects a fixed set of request parameters.

    A parameter listed in accepted is only rejected when sent with a
    different value.
    """

    def __init__(
        self, rejected: dict[str, dict], accepted: dict[str, Any] | None = None
    ) -> None:
        self.rejected = rejected
        self.accepted = accepted or {}
        self.requests: list[dict] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        for param, error in self.rejected.items():
            if param in body and body[param] != self.accepted.get(param, object()):
                return httpx2.Response(400, json=error)
        return httpx2.Response(200, json=COMPLETION)

    def client(self) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key="test",
            base_url=OPENAI_URL,
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle)),
        )


def _kwargs(**params) -> dict:
    return {
        "model": "gpt-6.1-sol",
        "messages": [{"role": "user", "content": "hi"}],
        **params,
    }


async def test_skip_authentication_returns_client_without_validation(hass):
    """The client helper preserves its original skip-authentication contract."""
    client = MagicMock()
    add_executor_job = AsyncMock()

    with (
        patch(
            "custom_components.extended_openai_conversation.helpers.AsyncOpenAI",
            return_value=client,
        ),
        patch.object(
            hass,
            "async_add_executor_job",
            add_executor_job,
        ),
    ):
        result = await get_authenticated_client(
            hass=hass,
            api_key="unused",
            base_url="https://missing.example.com/v1",
            api_version=None,
            organization=None,
            api_provider="openai",
            skip_authentication=True,
        )

    assert result is client
    add_executor_job.assert_awaited_once_with(_preload_openai_chat_resources, client)
    client.models.list.assert_not_called()


@pytest.mark.parametrize(
    "model",
    [
        "gpt-6.1-sol",
        "gpt-5",
        "gpt-5.2-mini",
        "gpt-10",
        "o1",
        "o3-mini",
        "o5",
        "openai/gpt-6",
    ],
)
def test_reasoning_models_use_max_completion_tokens(model):
    config = get_model_config(model, OLLAMA_URL)

    assert config["supports_max_completion_tokens"]
    assert not config["supports_max_tokens"]
    assert config["supports_reasoning_effort"]
    assert not config["supports_temperature"]


@pytest.mark.parametrize(
    "model", ["gpt-4o", "gpt-4.1-mini", "gpt-3.5-turbo", "chatgpt-4o-latest"]
)
def test_older_models_are_not_reasoning_models(model):
    assert not get_model_config(model, OLLAMA_URL)["supports_reasoning_effort"]


@pytest.mark.parametrize("base_url", [None, OPENAI_URL])
def test_unknown_model_on_openai_uses_max_completion_tokens(base_url):
    config = get_model_config("some-future-model", base_url)

    assert config["supports_max_completion_tokens"]
    assert not config["supports_max_tokens"]
    assert config["supports_temperature"]


@pytest.mark.parametrize("base_url", [OLLAMA_URL, AZURE_URL])
def test_unknown_model_elsewhere_uses_max_tokens(base_url):
    config = get_model_config("qwen3:8b", base_url)

    assert config["supports_max_tokens"]
    assert not config["supports_max_completion_tokens"]


async def test_rejected_max_tokens_retries_with_max_completion_tokens():
    server = FakeOpenAI({"max_tokens": MAX_TOKENS_REJECTED})
    unsupported: set[str] = set()

    response = await async_create_chat_completion(
        server.client(), unsupported, **_kwargs(max_tokens=500)
    )

    assert response.choices[0].message.content == "ok"
    assert len(server.requests) == 2
    assert "max_tokens" not in server.requests[1]
    assert server.requests[1]["max_completion_tokens"] == 500
    assert unsupported == {"max_tokens"}


async def test_remembered_rejection_is_applied_before_first_request():
    server = FakeOpenAI({"max_tokens": MAX_TOKENS_REJECTED})

    await async_create_chat_completion(
        server.client(), {"max_tokens"}, **_kwargs(max_tokens=500)
    )

    assert len(server.requests) == 1
    assert server.requests[0]["max_completion_tokens"] == 500


async def test_unsupported_sampling_value_is_dropped():
    server = FakeOpenAI({"temperature": _rejection("temperature", "unsupported_value")})
    unsupported: set[str] = set()

    await async_create_chat_completion(
        server.client(), unsupported, **_kwargs(temperature=0.5, top_p=1)
    )

    assert "temperature" not in server.requests[-1]
    assert server.requests[-1]["top_p"] == 1
    assert unsupported == {"temperature"}


async def test_both_token_params_rejected_gives_up_without_looping():
    server = FakeOpenAI(
        {
            "max_tokens": MAX_TOKENS_REJECTED,
            "max_completion_tokens": _rejection("max_completion_tokens"),
        }
    )

    await async_create_chat_completion(
        server.client(), set(), **_kwargs(max_tokens=500)
    )

    assert len(server.requests) == 3
    assert "max_tokens" not in server.requests[-1]
    assert "max_completion_tokens" not in server.requests[-1]


async def test_other_bad_requests_are_raised_without_retry():
    server = FakeOpenAI({"messages": _rejection("messages", "invalid_value")})

    with pytest.raises(BadRequestError):
        await async_create_chat_completion(server.client(), set(), **_kwargs())

    assert len(server.requests) == 1


async def test_rejected_param_outside_allowlist_is_not_dropped():
    server = FakeOpenAI({"tools": _rejection("tools")})

    with pytest.raises(BadRequestError):
        await async_create_chat_completion(
            server.client(),
            set(),
            **_kwargs(tools=TOOLS),
        )

    assert len(server.requests) == 1


async def test_reasoning_effort_rejected_with_tools_retries_with_none():
    server = FakeOpenAI(
        {"reasoning_effort": REASONING_EFFORT_WITH_TOOLS_REJECTED},
        accepted={"reasoning_effort": "none"},
    )
    unsupported: set[str] = set()

    response = await async_create_chat_completion(
        server.client(), unsupported, **_kwargs(reasoning_effort="low", tools=TOOLS)
    )

    assert response.choices[0].message.content == "ok"
    assert len(server.requests) == 2
    assert server.requests[1]["reasoning_effort"] == "none"
    assert server.requests[1]["tools"] == TOOLS


async def test_reasoning_effort_with_tools_rejection_is_remembered():
    server = FakeOpenAI(
        {"reasoning_effort": REASONING_EFFORT_WITH_TOOLS_REJECTED},
        accepted={"reasoning_effort": "none"},
    )
    unsupported: set[str] = set()
    client = server.client()

    await async_create_chat_completion(
        client, unsupported, **_kwargs(reasoning_effort="low", tools=TOOLS)
    )
    await async_create_chat_completion(
        client, unsupported, **_kwargs(reasoning_effort="low", tools=TOOLS)
    )

    assert len(server.requests) == 3
    assert server.requests[2]["reasoning_effort"] == "none"


async def test_reasoning_effort_kept_without_tools_after_tools_rejection():
    server = FakeOpenAI(
        {"reasoning_effort": REASONING_EFFORT_WITH_TOOLS_REJECTED},
        accepted={"reasoning_effort": "none"},
    )
    unsupported: set[str] = set()
    client = server.client()

    await async_create_chat_completion(
        client, unsupported, **_kwargs(reasoning_effort="low", tools=TOOLS)
    )
    server.rejected = {}
    await async_create_chat_completion(
        client, unsupported, **_kwargs(reasoning_effort="high")
    )

    assert server.requests[-1]["reasoning_effort"] == "high"


async def test_reasoning_effort_none_rejected_with_tools_is_raised():
    server = FakeOpenAI({"reasoning_effort": REASONING_EFFORT_WITH_TOOLS_REJECTED})

    with pytest.raises(BadRequestError):
        await async_create_chat_completion(
            server.client(), set(), **_kwargs(reasoning_effort="none", tools=TOOLS)
        )

    assert len(server.requests) == 1
