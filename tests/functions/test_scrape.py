"""Tests for ScrapeFunction using yaml definitions."""

from unittest.mock import AsyncMock, patch

import pytest

# Import Tools and test helpers
from custom_components.extended_openai_conversation.functions import ScrapeFunction
from homeassistant.const import CONF_RESOURCE
from tests.helpers import prepare_function_tool_from_yaml


class TestScrapeFunctionYaml:
    """Test ScrapeFunction using yaml definitions."""

    @pytest.fixture
    def function(self):
        """Create ScrapeFunction instance."""
        return ScrapeFunction()

    async def test_execute_scrape_from_yaml(
        self, hass, function, exposed_entities, llm_context
    ):
        """Test web scraping from yaml definition."""
        # Load function from yaml
        function_tool = prepare_function_tool_from_yaml("scrape_example.yaml")
        function_config = function_tool["function"]

        with (
            patch(
                "custom_components.extended_openai_conversation.functions.web.rest.create_rest_data_from_config"
            ) as mock_rest,
            patch(
                "custom_components.extended_openai_conversation.functions.web.scrape.coordinator.ScrapeCoordinator"
            ) as mock_coordinator_class,
        ):
            from bs4 import BeautifulSoup

            mock_rest_data = AsyncMock()
            mock_rest.return_value = mock_rest_data

            mock_coordinator = AsyncMock()
            # Mock Hacker News HTML structure
            html = """
            <html>
                <tr class="athing">
                    <td class="title">
                        <span class="titleline">
                            <a href="https://example.com/article">Test Article Title</a>
                        </span>
                    </td>
                </tr>
                <tr>
                    <td colspan="2">
                        <span class="score">123 points</span>
                    </td>
                </tr>
            </html>
            """
            mock_coordinator.data = BeautifulSoup(html, "html.parser")
            mock_coordinator.async_config_entry_first_refresh = AsyncMock()
            mock_coordinator_class.return_value = mock_coordinator

            # Arguments based on yaml spec parameters (category is optional)
            arguments = {}

            result = await function.execute(
                hass, function_config, arguments, llm_context, exposed_entities
            )

            # Should return scraped data
            assert result is not None

    async def test_execute_scrape_twice_renders_each_call(
        self, hass, function, exposed_entities, llm_context
    ):
        """Test a second call scrapes the URL from its own arguments."""
        function_config = function.validate_schema(
            {
                "type": "scrape",
                "resource_template": "https://example.com/{{ category }}",
                "sensor": [{"select": "title", "name": "title"}],
            }
        )
        urls = []

        def create_rest_data(hass, rest_config):
            urls.append(rest_config[CONF_RESOURCE])
            rest_data = AsyncMock()
            rest_data.set_url = lambda url: urls.append(url)
            rest_data.data = "<html><title>Page</title></html>"
            rest_data.headers = {}
            return rest_data

        with patch(
            "custom_components.extended_openai_conversation.functions.web.rest.create_rest_data_from_config",
            side_effect=create_rest_data,
        ):
            for category in ("world", "technology"):
                await function.execute(
                    hass,
                    function_config,
                    {"category": category},
                    llm_context,
                    exposed_entities,
                )

        assert urls == ["https://example.com/world", "https://example.com/technology"]
