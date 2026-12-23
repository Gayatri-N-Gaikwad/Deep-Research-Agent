"""Prove that offline tests cannot see real API keys."""

import os

from dotenv import load_dotenv
import pytest

from research_agent.nodes.llm_providers import PROVIDER_REGISTRY, get_llm_for_provider
from research_agent.nodes.search_tracks import get_tavily_client
from research_agent.tests.conftest import API_KEY_ENV_VARS


def test_api_keys_are_blank_even_after_load_dotenv(tmp_path):
    """Keys stay blank after a .env reload, so no real client can be built."""
    env_file = tmp_path / ".env"
    env_file.write_text("".join(f"{name}=from-dotenv\n" for name in API_KEY_ENV_VARS))
    load_dotenv(env_file)

    assert {name: os.environ[name] for name in API_KEY_ENV_VARS} == dict.fromkeys(API_KEY_ENV_VARS, "")
    for provider in PROVIDER_REGISTRY:
        with pytest.raises(ValueError, match="is not set"):
            get_llm_for_provider(provider)
    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        get_tavily_client()
