"""Offline tests: an unsure direct answer goes to a search once, and a sure one stays labelled as unchecked."""

import pytest

from research_agent.graph import build_graph, get_graph_invoke_config, route_after_direct_answer
from research_agent.main import pretty_print_state
from research_agent.nodes import synthesis
from research_agent.nodes.direct_answer import DirectAnswer, direct_answer
from research_agent.nodes.synthesis import synthesize
from research_agent.state import create_initial_state
from research_agent.tests.test_direct_answer import MockLLMWrapper

LABEL = "From model knowledge, not checked against sources"
DRAFT = "The capital is Canberra."


def _direct(confidence, answer=DRAFT):
    state = {**create_initial_state("What is the capital of Australia?"), "difficulty": "direct"}
    return direct_answer(state, llm=MockLLMWrapper(DirectAnswer(answer=answer, confidence=confidence)))


@pytest.mark.parametrize("confidence", ["high", "medium"])
def test_a_sure_answer_stays_direct_and_is_labelled(confidence):
    state = _direct(confidence)
    assert (state["difficulty"], state["answer"], state["direct_confidence"]) == ("direct", DRAFT, confidence)
    assert route_after_direct_answer(state) == "synthesis"
    answer = synthesize(state, make_llm=lambda provider: pytest.fail("no LLM call on the direct route"))
    assert answer.text == f"{LABEL}:\n{DRAFT}"
    assert (answer.route, answer.generator, answer.citations, answer.token_count) == ("direct", "direct", {}, None)
    assert answer.confidence == "medium"  # nothing was checked, so never "high"


@pytest.mark.parametrize("confidence", ["low", "", "  ", "High", "very high", "high or medium", "0.9"])
def test_any_other_confidence_escalates_and_clears_the_draft(confidence):
    state = _direct(confidence)
    assert (state["difficulty"], state["answer"], state["direct_confidence"]) == ("shallow", None, confidence)
    assert route_after_direct_answer(state) == "shallow_search"


def test_an_empty_answer_escalates_whatever_its_confidence():
    assert _direct("high", " ")["difficulty"] == "shallow"


def _run(monkeypatch, confidence):
    """Run the real graph with a fake router, model and search; returns (state, searches)."""
    searches = []

    def search(state):
        searches.append(state["raw_query"])
        return {**state, "evidence": [{
            "source_url": "https://reuters.com/a", "title": "Australia", "content": "Canberra is the capital.",
            "track_id": 0, "sub_query": state["raw_query"],
        }]}

    monkeypatch.setattr("research_agent.graph.query_understanding", lambda state: state)
    monkeypatch.setattr("research_agent.graph.difficulty_router", lambda state: {**state, "difficulty": "direct"})
    monkeypatch.setattr("research_agent.graph.direct_answer", lambda state: {**_direct(confidence)})
    monkeypatch.setattr("research_agent.graph.shallow_search", search)
    monkeypatch.setattr(synthesis.synthesis_config, "SYNTHESIS_TEMPLATE_ONLY", True)
    state = build_graph().invoke(create_initial_state("What is the capital of Australia?"), config=get_graph_invoke_config())
    return state, searches


def test_an_unsure_answer_is_searched_exactly_once(monkeypatch, capsys):
    state, searches = _run(monkeypatch, "low")
    assert len(searches) == 1
    assert state["final_answer"].route == "direct \u2192 shallow"
    assert state["answer"] is None and DRAFT not in state["final_answer"].text
    pretty_print_state(state)
    assert "Route Selected: Direct \u2192 Shallow" in capsys.readouterr().out


def test_a_sure_answer_is_never_searched(monkeypatch, capsys):
    state, searches = _run(monkeypatch, "high")
    assert searches == [] and state["final_answer"].route == "direct"
    pretty_print_state(state)
    out = capsys.readouterr().out
    assert LABEL in out and "Route Selected: Direct\n" in out
    assert "Synthesis:           not used" in out
