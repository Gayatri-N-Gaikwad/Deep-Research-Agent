"""Offline tests for the opt-in cache of plans and search results."""

from pathlib import Path

import pytest

from research_agent import run_cache
from research_agent.nodes.planner import ResearchPlan, planner
from research_agent.nodes.search_tracks import search_single_track
from research_agent.state import create_initial_state


class _Tavily:
    def __init__(self):
        self.calls = 0

    def search(self, query, max_results):
        self.calls += 1
        return {"results": [{"url": f"https://a.com/{self.calls}", "title": "T", "content": "भारत"}]}


class _PlannerLLM:
    def __init__(self):
        self.calls = 0

    def with_structured_output(self, _schema):
        return self

    def invoke(self, _messages):
        self.calls += 1
        return ResearchPlan(plan="p", sub_queries=[f"a{self.calls}", f"b{self.calls}"])


def test_cache_is_off_by_default():
    client = _Tavily()
    assert search_single_track("q", 0, client=client) != search_single_track("q", 0, client=client)
    assert client.calls == 2


def test_cached_search_is_reused_and_retagged(monkeypatch, tmp_path):
    monkeypatch.setenv(run_cache.CACHE_DIR_ENV_VAR, str(tmp_path))
    client = _Tavily()
    first = search_single_track("q", 0, client=client)
    second = search_single_track("q", 5, client=client)
    assert client.calls == 1
    assert second == [{**first[0], "track_id": 5}]
    search_single_track("other", 0, client=client)
    assert client.calls == 2


def test_cached_plan_keeps_sub_queries_stable_between_runs(monkeypatch, tmp_path):
    monkeypatch.setenv(run_cache.CACHE_DIR_ENV_VAR, str(tmp_path))
    llm = _PlannerLLM()
    runs = [planner(create_initial_state("q"), llm=llm)["sub_queries"] for _ in range(2)]
    assert runs == [["a1", "b1"], ["a1", "b1"]]
    assert llm.calls == 1


def test_relative_standard_folder_is_inside_the_repository_and_ignored_by_git(monkeypatch, tmp_path):
    """The value used in .env works from any working directory and can never be committed."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(run_cache.CACHE_DIR_ENV_VAR, run_cache.STANDARD_CACHE_DIR)
    repository = Path(run_cache.__file__).resolve().parents[1]
    assert run_cache.cache_folder() == repository / ".research_cache"
    assert ".research_cache/" in (repository / ".gitignore").read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("folder", ["research_agent/cache", "cache", "."])
def test_any_other_folder_inside_the_repository_is_refused(monkeypatch, folder):
    monkeypatch.setenv(run_cache.CACHE_DIR_ENV_VAR, folder)
    with pytest.raises(ValueError, match="git-ignored"):
        search_single_track("q", 0, client=_Tavily())


def test_failed_searches_are_not_cached(monkeypatch, tmp_path):
    monkeypatch.setenv(run_cache.CACHE_DIR_ENV_VAR, str(tmp_path))

    class _Failing:
        def search(self, **_kwargs):
            raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        search_single_track("q", 0, client=_Failing())
    assert list(tmp_path.iterdir()) == []
