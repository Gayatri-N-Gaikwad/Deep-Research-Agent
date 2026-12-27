"""Offline tests for the opt-in cache of plans and search results."""

import json
from pathlib import Path

import pytest

from research_agent import run_cache
from research_agent.evidence_models import EvidenceItem, VerificationReport
from research_agent.nodes.cross_verification import cross_verification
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


class _VerifierLLM:
    def __init__(self, *responses):
        self.responses = list(responses)

    def with_structured_output(self, _schema):
        return self

    def invoke(self, _messages):
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _verify(*responses, **extra):
    item = EvidenceItem(
        id="E1", url="https://a.com/1", normalized_url="https://a.com/1", domain="a.com", title="T",
        content="Sales were 5 million in 2024.", matched_sub_queries=["sq"], rank=1, retrieved_at="now",
    )
    state = {**create_initial_state("q"), "sub_queries": ["sq"], "evidence_store": [item], **extra}
    return cross_verification(state, llm=_VerifierLLM(*responses))


def _report(claim="Sales were 5 million in 2024", **extra):
    return {
        "claims": [{
            "claim": claim, "sub_query": "sq", "supporting_ids": ["E1"], "contradicting_ids": [],
            "status": "single_source", "note": "",
        }],
        "conflicts": [], "uncovered_sub_queries": [], "overall_reliability": "low", "summary": "s", **extra,
    }


def _saved_responses(folder):
    paths = sorted(folder.glob("verification-*.json"))
    return [json.loads(path.read_text(encoding="utf-8"))["value"] for path in paths]


def test_every_verifier_response_is_saved_and_none_is_reused(monkeypatch, tmp_path):
    monkeypatch.setenv(run_cache.CACHE_DIR_ENV_VAR, str(tmp_path))
    _verify(_report("first run"))
    out = _verify(_report("second run"))
    assert out["verification_report"].claims[0].claim == "second run"
    saved = _saved_responses(tmp_path)
    assert {s["response"]["claims"][0]["claim"] for s in saved} == {"first run", "second run"}
    assert all(s["raw_query"] == "q" and s["shown_ids"] == ["E1"] and s["attempt"] == 1 for s in saved)
    VerificationReport(**saved[0]["response"])


def test_saved_responses_hold_no_keys_or_account_ids(monkeypatch, tmp_path):
    """Provider error texts can name the account, so only the error's type is saved."""
    monkeypatch.setenv(run_cache.CACHE_DIR_ENV_VAR, str(tmp_path))
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret123")
    error = RuntimeError("Limit reached for organization org_01abc with key gsk_secret123")
    _verify(error, _report("quotes gsk_secret123", response_metadata={"id": "org_01abc"}))
    saved = _saved_responses(tmp_path)
    assert sorted((s["attempt"], s["error"]) for s in saved) == [(1, "RuntimeError"), (2, None)]
    text = "".join(path.read_text(encoding="utf-8") for path in tmp_path.iterdir())
    assert "gsk_secret123" not in text and "org_01abc" not in text


def test_verifier_responses_are_not_saved_when_the_cache_is_off(tmp_path):
    _verify(_report())
    assert list(tmp_path.iterdir()) == []
