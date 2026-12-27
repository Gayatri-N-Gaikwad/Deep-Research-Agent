"""Offline tests: a comparison is never answered from one shallow search."""

import json
from pathlib import Path

import pytest

from research_agent.nodes.difficulty_router import DIFFICULTY_ROUTER_SYSTEM_PROMPT, DifficultyClassification, difficulty_router
from research_agent.tests.test_difficulty_router import MockLLMWrapper

NORWAY = "Which country had a higher EV share of new car sales in 2024, Norway or Germany?"
LIVE_RUNS = sorted((Path(__file__).parent / "fixtures" / "live_runs").glob("*.json"))


def _route(query, intent, llm_says):
    llm = MockLLMWrapper(DifficultyClassification(difficulty=llm_says, reasoning="r"))
    return difficulty_router({"raw_query": query, "intent": intent, "entities": [], "constraints": []}, llm=llm)["difficulty"]


def test_a_comparison_labelled_shallow_goes_deep_and_is_logged(caplog):
    with caplog.at_level("INFO", logger="research_agent.nodes.difficulty_router"):
        assert _route(NORWAY, "comparative", "shallow") == "deep"
    assert "shallow -> deep" in caplog.text


@pytest.mark.parametrize(("query", "intent", "route"), [
    ("What is the current population of Japan?", "factual", "shallow"),
    ("How do I renew an Indian passport?", "procedural", "shallow"),
    ("Is 7 larger than 5?", "comparative", "direct"),  # a fixed fact, even as a comparison
    (NORWAY, "comparative", "deep"),
])
def test_every_other_route_is_kept(query, intent, route, caplog):
    with caplog.at_level("INFO", logger="research_agent.nodes.difficulty_router"):
        assert _route(query, intent, route) == route
    assert "shallow -> deep" not in caplog.text


def test_the_prompt_shows_the_example_under_deep():
    deep = DIFFICULTY_ROUTER_SYSTEM_PROMPT.split("3. 'deep'")[1].split("CRITICAL RULES")[0]
    assert NORWAY in deep


@pytest.mark.parametrize("path", LIVE_RUNS, ids=lambda path: path.stem)
@pytest.mark.parametrize("intent", ["factual", "comparative", "exploratory", "procedural"])
def test_saved_live_runs_keep_their_deep_route(path, intent):
    """They have sub-queries, so the router said deep. The intent was not saved, so all are tried."""
    run = json.loads(path.read_text(encoding="utf-8"))
    assert run["sub_queries"] and _route(run["raw_query"], intent, "deep") == "deep"
