"""Offline tests: the verifier's token estimate against measured calls, and what is trimmed to fit."""

import importlib

import pytest

from research_agent import refinement_config
from research_agent.tests.test_explanation_period import CASES, RUNS
from research_agent.tests.test_stage7_signoff import _item

verifier = importlib.import_module("research_agent.nodes.cross_verification")


def _build(case):
    return verifier._build_budgeted_prompt(case.raw_query, case.sub_queries, case.items, case.pinned_ids)


@pytest.mark.parametrize("name", list(CASES))
def test_the_estimate_is_at_most_six_percent_above_the_measured_input(monkeypatch, name):
    """The saved calls were made with the older, untrimmed prompt, so it is rebuilt here."""
    monkeypatch.setattr(verifier, "_shown_content", lambda item, _limit=None: (
        item.content if len(item.content) <= 1000 else item.content[:1000].rstrip() + "..."
    ))
    case = CASES[name]
    prompt = verifier._build_user_prompt(case.raw_query, case.sub_queries, case.items)
    measured = RUNS[name, "groq"]["tokens"]["input_tokens"]
    assert measured <= verifier._estimate_prompt_tokens(prompt) <= 1.06 * measured


def test_chinese_text_and_tables_cost_more_than_plain_words():
    assert verifier._estimate_tokens("全年出货量为") == 3
    assert verifier._estimate_tokens("| 16.9 | 24.5% |") == 10
    assert verifier._estimate_tokens("sales grew strongly") == 4


def test_the_pc_case_stays_under_6500_tokens_with_its_measured_output():
    prompt, limits = _build(CASES["pc"])
    outputs = [RUNS["pc", provider]["tokens"]["output_tokens"] for provider in ("groq", "gemini")]
    tokens = verifier._estimate_prompt_tokens(prompt)
    assert tokens <= refinement_config.VERIFIER_PROMPT_TOKEN_BUDGET == 5200
    assert tokens + max(outputs) < 6500
    better = {i.id for i in CASES["pc"].items if verifier.source_tier(i.url, i.title, i.content) != "low"}
    assert not set(limits) & better & set(CASES["pc"].pinned_ids)  # no pinned page of any value is cut


@pytest.mark.parametrize("name", ["ev", "control"])
def test_prompts_within_the_budget_are_not_shortened(name):
    assert _build(CASES[name])[1] == {}


def test_empty_table_rows_and_a_repeated_title_are_not_sent():
    item = _item(1, "a.com", "# Title\nText - with | bars.\n|  |  |\n| --- | :-: |\n| A | 1 |\n## Part\nEnd", "Title - A")
    assert verifier._shown_content(item) == "Text - with | bars.\n| A | 1 |\n## Part\nEnd"


def test_low_tier_pages_are_shortened_first_even_when_pinned(monkeypatch):
    items = [_item(1, "youtube.com", "word " * 180), _item(2, "a.com", "word " * 180), _item(3, "b.com", "word " * 180)]
    full = verifier._estimate_prompt_tokens(verifier._build_user_prompt("q", ["s"], items))
    monkeypatch.setattr(refinement_config, "VERIFIER_PROMPT_TOKEN_BUDGET", full - 50)
    assert list(verifier._build_budgeted_prompt("q", ["s"], items, ["E1", "E2"])[1]) == ["E1"]
