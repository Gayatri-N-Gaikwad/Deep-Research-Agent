"""Shared fixtures: keep offline tests away from live APIs."""

import pytest

from research_agent.nodes.llm_providers import PROVIDER_REGISTRY
from research_agent.run_cache import CACHE_DIR_ENV_VAR

# Registry keys, plus Tavily, the disabled Mistral provider, and SDK fallback names.
API_KEY_ENV_VARS = sorted(
    {config.env_var for config in PROVIDER_REGISTRY.values()}
    | {"TAVILY_API_KEY", "MISTRAL_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"}
)


@pytest.fixture(autouse=True)
def blank_api_keys(request, monkeypatch):
    """Blank every API key unless the test is marked integration.

    Keys are set to "" rather than deleted: load_dotenv() would refill deleted keys
    from .env, but it never overrides a variable that exists, even an empty one.
    """
    if request.node.get_closest_marker("integration"):
        return
    for name in API_KEY_ENV_VARS:
        monkeypatch.setenv(name, "")
    monkeypatch.setenv(CACHE_DIR_ENV_VAR, "")
