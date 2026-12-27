"""Offline tests: Gartner is a known organization, so its page is pinned and its figure is required."""

from research_agent.nodes.cross_verification import select_first_pass
from research_agent.nodes.refinement_verification import _organization_pin_ids
from research_agent.query_requirements import query_requirements, requirement_issues
from research_agent.evidence_models import VerificationReport
from research_agent.source_tiers import source_tier
from research_agent.statement_policy import build_statement_plan
from research_agent.tests.live_replay import PC, load_run, replay_run, run_items


def test_the_question_requires_a_figure_from_gartner():
    run = load_run(PC)
    assert query_requirements(run["raw_query"]).organizations == ("IDC", "Gartner")
    report = VerificationReport(claims=[], overall_reliability="low", summary="")
    missing = [i.target for i in requirement_issues(report, run["raw_query"], run["sub_queries"]) if i.type == "missing_organization"]
    assert missing == ["IDC", "Gartner"]


def test_gartners_own_page_is_shown_and_pinned_in_the_first_round():
    run = load_run(PC)
    first = [item for item in run_items(run) if item.batch_index == 0]
    assert "E13" not in run["rounds"][0]["shown_ids"]  # what happened in the live run
    selected, pinned = select_first_pass(first, run["sub_queries"], run["raw_query"])
    assert "E13" in pinned and "E13" in [item.id for item in selected]


def test_gartners_pages_are_pinned_for_the_second_round():
    run = load_run(PC)
    assert {"E13"} <= _organization_pin_ids(run_items(run), run["raw_query"])


def test_gartners_page_is_authoritative_and_named_as_gartner():
    assert source_tier("https://www.gartner.com/en/newsroom/x") == "authoritative"
    assert source_tier("https://gartner-data.com/x") == "unrated"
    statement = next(s for s in build_statement_plan(replay_run(PC)).statements if "1.3" in s.text)
    assert "Gartner" in statement.sources and "weak_sources" not in statement.reasons


def test_an_ai_written_encyclopedia_is_a_low_tier_source():
    assert source_tier("https://grokipedia.com/page/Market_share") == "low"
    assert source_tier("https://notgrokipedia.com/page") == "unrated"
