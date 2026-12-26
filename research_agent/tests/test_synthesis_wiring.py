"""Offline tests: every route and every deep exit reaches synthesis, and the CLI shows the final answer first."""

import io
import sys
from unittest.mock import patch

import pytest

from research_agent.answer_models import Citation, FinalAnswer
from research_agent.graph import build_graph, get_graph_invoke_config
from research_agent.main import _configure_cli_encoding, pretty_print_state
from research_agent.nodes.sufficiency_check import finalize_refinement_stop
from research_agent.refinement_config import RECURSION_LIMIT_MARGIN, get_recursion_limit
from research_agent.state import create_initial_state
from research_agent.tests.test_statement_policy import _c, _state

LOOP = ("sufficiency_check", "refinement_planner", "refinement_search", "refinement_verification")


def _run(difficulty="deep", exit_node="sufficiency_check", rounds=0, config=None):
    """Run the real graph with stand-in nodes; the deep route stops at exit_node after some rounds."""
    ready = _state([_c(ids=("E1", "E2"), status="consistent")])
    visits = []

    def step(name):
        def node(state):
            visits.append(name)
            if name == "difficulty_router":
                return {**state, "difficulty": difficulty}
            if name == "direct_answer":
                return {**state, "answer": "4", "direct_confidence": "high"}
            if name == "timed_cross_verification":
                return {**state, **{k: ready[k] for k in ("verification_report", "evidence_store", "sub_queries")}}
            if name == exit_node and visits.count(name) > rounds:
                return finalize_refinement_stop(state, "budget_exhausted")
            return state
        return node

    names = (
        "query_understanding", "difficulty_router", "shallow_search", "direct_answer", "planner", "timed_search_tracks",
        "hybrid_retrieval", "evidence_store_node", "timed_cross_verification", *LOOP,
    )
    patches = [patch(f"research_agent.graph.{name}", step(name)) for name in names]
    for p in patches:
        p.start()
    try:
        app = build_graph()
    finally:
        for p in patches:
            p.stop()
    return app.invoke(create_initial_state("Electric car sales 2024"), config=config or get_graph_invoke_config())


@pytest.mark.parametrize("exit_node", LOOP)
def test_every_deep_exit_ends_with_a_final_answer(exit_node):
    state = _run(exit_node=exit_node)
    assert state["stop_reason"] == "budget_exhausted"
    assert isinstance(state["final_answer"], FinalAnswer) and "[E1][E2]" in state["final_answer"].text
    assert state["answer"] is None  # reserved for the direct route's raw output


@pytest.mark.parametrize(("difficulty", "answer"), [("direct", "4"), ("shallow", None)])
def test_the_other_routes_end_with_a_final_answer_too(difficulty, answer):
    state = _run(difficulty)
    assert state["final_answer"].route == difficulty and state["answer"] == answer


def test_recursion_margin_covers_the_synthesis_step():
    """A full round plus synthesis runs 13 nodes, and LangGraph needs a limit one above that."""
    needed = get_recursion_limit() - RECURSION_LIMIT_MARGIN + 2
    assert needed < get_recursion_limit()
    state = _run(exit_node="sufficiency_check", rounds=1, config={"recursion_limit": needed})
    assert state["final_answer"] is not None


def test_generator_and_tokens_are_logged_for_every_answer(caplog):
    with caplog.at_level("INFO", logger="research_agent"):
        _run()
    assert "synthesis completed" in caplog.text and "generator=template" in caplog.text and "tokens=None" in caplog.text


# --- CLI ---

def _answer(**changes):
    return FinalAnswer(**{
        "text": "Sales reached 17 million [E2].\nWe could not answer one part of the question.",
        "citations": {"E2": Citation(title="EV sales", url="https://reuters.com/a", tier="reputable")},
        "confidence": "medium", "caveats": ["We could not tell when this source was published: E2."], "route": "deep", "language": "en",
        "generator": "groq", "token_count": 1234, **changes,
    })


def _printed(capsys, answer):
    state = _state([_c(ids=("E2",))], final_answer=answer)
    pretty_print_state(state)
    return capsys.readouterr().out


def test_cli_prints_the_answer_before_the_diagnostics(capsys):
    out = _printed(capsys, _answer())
    parts = [
        "ANSWER", "Sales reached 17 million [E2].", "We could not answer one part of the question.", "Confidence: medium",
        "Caveats (1):", "We could not tell when this source was published: E2.", "Sources (1):",
        "[E2] EV sales (reputable)", "https://reuters.com/a", "EXECUTION SUMMARY",
    ]
    assert [out.index(part) for part in parts] == sorted(out.index(part) for part in parts)
    assert "Synthesis:           groq (openai/gpt-oss-120b), 1234 tokens" in out


def test_cli_lists_only_cited_sources(capsys):
    top = _printed(capsys, _answer()).split("EXECUTION SUMMARY")[0]
    assert "iea.org" not in top and "a.com" not in top.replace("reuters.com", "")


def test_cli_says_when_code_wrote_the_answer(capsys):
    out = _printed(capsys, _answer(generator="template", token_count=None, caveats=[], citations={}))
    assert "Synthesis:           template (no LLM wording used)" in out
    assert "Sources (0):" in out and "Caveats" not in out.split("EXECUTION SUMMARY")[0]


def test_cli_counts_statements_worded_by_the_template(capsys):
    out = _printed(capsys, _answer(template_statements=["S1", "S4"]))
    assert "2 statement(s) worded by the template" in out


def test_cli_without_a_final_answer_is_unchanged(capsys):
    out = _printed(capsys, None)
    assert "ANSWER" not in out and "Synthesis:" not in out and "EXECUTION SUMMARY" in out


def test_answer_prints_on_a_windows_code_page(monkeypatch):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    _configure_cli_encoding()
    pretty_print_state(_state([_c()], final_answer=_answer(text="EV\u2011Volumes \u2248 25% \u201cबिक्री\u201d [E2].")))
    sys.stdout.flush()
    assert "बिक्री" in raw.getvalue().decode("utf-8")
