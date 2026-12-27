"""Offline tests: a shallow answer says only what a quoted passage of a found page shows."""

import json

import pytest

from research_agent import synthesis_config
from research_agent.nodes import rate_limited_llm
from research_agent.nodes.synthesis import synthesize
from research_agent.shallow_synthesis import ShallowDraft, build_shallow_messages
from research_agent.state import create_initial_state
from research_agent.synthesis_prompt import estimate_prompt_tokens
from research_agent.tests.test_stage7_signoff import _item
from research_agent.tests.test_synthesis import FakeLLM, RateLimited

QUERY = "How many electric cars were sold in 2024?"
IEA = _item(1, "iea.org", "Electric car sales exceeded 17 million in 2024. Sales did not fall in Europe. BNEF counts vans.")
BLOG = _item(2, "a.com", "In 2024, 17 million electric cars were sold, the IEA said. Profits rose 5%.")
OLD = _item(3, "b.com", "In 2019, 2 million electric cars were sold.")
JUNK = _item(4, "reddit.com", "I think 17 million electric cars were sold in 2024.")
STORE = [IEA, BLOG, OLD]
EXCEEDED = ("Electric car sales exceeded 17 million in 2024.", {"E1": "Electric car sales exceeded 17 million in 2024"})
NO_ANSWER = "We could not confirm an answer to this question."


def _draft(*sentences):
    return ShallowDraft(sentences=[
        {"text": text, "quotes": [{"evidence_id": eid, "text": quote} for eid, quote in quotes.items()]}
        for text, quotes in sentences
    ])


@pytest.fixture
def run(monkeypatch):
    """Answer with fake providers; returns (answer, fake LLMs)."""
    monkeypatch.setattr(rate_limited_llm.time, "sleep", lambda seconds: None)

    def start(*groq, gemini=(), store=STORE, query=QUERY, **state):
        llms = {"groq": FakeLLM(*groq), "gemini": FakeLLM(*gemini)}
        state = {**create_initial_state(query), "difficulty": "shallow", "evidence_store": store, **state}
        return synthesize(state, make_llm=llms.__getitem__), llms

    return start


def test_code_adds_the_source_and_the_citation(run):
    answer, llms = run(_draft(EXCEEDED))
    assert answer.text == "According to IEA: Electric car sales exceeded 17 million in 2024 [E1]."
    assert (answer.confidence, answer.route, answer.generator, answer.token_count) == ("medium", "shallow", "groq", 100)
    assert list(answer.citations) == ["E1"] and answer.citations["E1"].tier == "authoritative"
    assert len(llms["groq"].calls) == 1 and llms["gemini"].calls == []


def test_unrated_sites_are_hedged_with_low_confidence(run):
    answer, _ = run(_draft(("In 2024, 17 million electric cars were sold.", {"E2": "In 2024, 17 million electric cars were sold"})))
    assert answer.text.startswith("According to a.com: ") and "source quality not established" in answer.text
    assert answer.confidence == "low"


def test_only_low_tier_pages_give_low_confidence_and_say_so(run):
    answer, _ = run(_draft(("17 million electric cars were sold in 2024.", {"E4": "17 million electric cars were sold in 2024"})), store=[JUNK])
    assert answer.confidence == "low"
    assert "We found only low-quality sources for this question." in answer.caveats


def test_the_organizations_own_page_is_named_first(run):
    both = ("17 million electric cars were sold in 2024.", {
        "E2": "In 2024, 17 million electric cars were sold", "E1": "Electric car sales exceeded 17 million in 2024"})
    exceeded = (EXCEEDED[0], {"E2": both[1]["E2"], **EXCEEDED[1]})
    answer, _ = run(_draft(exceeded), _draft())
    assert "[E1]" in answer.text and "[E2]" not in answer.text  # E2 does not say "exceeded"
    plain = _item(1, "iea.org", "In 2024, 17 million electric cars were sold worldwide.")
    answer, _ = run(_draft((both[0], {"E2": both[1]["E2"], "E1": both[1]["E2"]})), store=[plain, BLOG])
    assert "[E1][E2]" in answer.text and answer.text.startswith("According to IEA and a.com")


BAD = {
    "a quote that is not on the page": ("Electric car sales exceeded 17 million in 2024.", {"E1": "Electric car sales exceeded 17 million units"}),
    "an unknown page": (EXCEEDED[0], {"E9": EXCEEDED[1]["E1"]}),
    "no quote": (EXCEEDED[0], {}),
    "a figure that is not in the quote": ("Electric car sales exceeded 18 million in 2024.", EXCEEDED[1]),
    "a figure from elsewhere on the page": ("Electric car profits rose 5% in 2024.", {"E2": "In 2024, 17 million electric cars were sold"}),
    "a year that is not on the page": ("Electric car sales exceeded 17 million in 2023.", EXCEEDED[1]),
    "a reversed direction": ("Electric car sales fell below 17 million in 2024.", EXCEEDED[1]),
    "a lost negation": ("Sales fell in Europe.", {"E1": "Sales did not fall in Europe"}),
    "a name that is not on the page": ("Electric car sales exceeded 17 million in 2024, led by Tesla.", EXCEEDED[1]),
    "an organization the quote does not credit": ("BNEF says electric car sales exceeded 17 million in 2024.", EXCEEDED[1]),
    "another year than the one asked about": ("In 2019, 2 million electric cars were sold.", {"E3": "In 2019, 2 million electric cars were sold"}),
    "its own citation": ("Electric car sales exceeded 17 million in 2024 [E1].", EXCEEDED[1]),
    "two sentences": ("Electric car sales exceeded 17 million in 2024. Sales exceeded 17 million.", EXCEEDED[1]),
    "an empty text": (" ", EXCEEDED[1]),
}


@pytest.mark.parametrize("bad", BAD.values(), ids=BAD)
def test_unsupported_sentences_are_retried_and_then_left_out(run, bad):
    answer, llms = run(_draft(bad), _draft(bad))
    assert len(llms["groq"].calls) == 2
    assert answer.text == NO_ANSWER and answer.citations == {} and answer.confidence == "low"
    assert "We left out a claim because we could not confirm it on its cited page." in answer.caveats


def test_a_year_missing_from_the_page_is_refused_when_the_question_names_none(run):
    bad = BAD["a year that is not on the page"]
    answer, llms = run(_draft(bad), _draft(bad), query="How many electric cars were sold?")
    assert answer.text == NO_ANSWER
    assert "the page does not mention 2023" in llms["groq"].calls[1][-1]["content"]


def test_a_corrected_sentence_is_used_and_the_good_one_is_kept(run):
    good = ("In 2024, 17 million electric cars were sold.", {"E2": "In 2024, 17 million electric cars were sold"})
    answer, llms = run(_draft(good, BAD["a figure that is not in the quote"]), _draft(EXCEEDED))
    assert len(answer.text.splitlines()) == 2 and "18 million" not in answer.text
    assert not any("left out" in caveat for caveat in answer.caveats)
    retry = llms["groq"].calls[1][-1]["content"]
    assert "18 million" in retry and good[0] not in retry


def test_an_equal_sentence_is_shown_once(run):
    assert len(run(_draft(EXCEEDED, EXCEEDED))[0].text.splitlines()) == 1


def test_an_unknown_period_is_marked(run):
    undated = _item(1, "iea.org", "Electric car sales exceeded 17 million.")
    answer, _ = run(_draft(("Electric car sales exceeded 17 million.", {"E1": "Electric car sales exceeded 17 million"})), store=[undated])
    assert "we could not confirm this applies to 2024" in answer.text and answer.confidence == "low"


def test_no_answer_on_the_pages_is_said_plainly(run):
    answer, llms = run(_draft())
    assert answer.text == NO_ANSWER and answer.confidence == "low" and len(llms["groq"].calls) == 1


def test_no_usable_page_makes_no_call(run):
    answer, llms = run(store=[])
    assert answer.text == NO_ANSWER and llms["groq"].calls == []


def test_failed_providers_are_reported(run):
    answer, _ = run(RuntimeError("down"), gemini=(RuntimeError("down"),))
    assert answer.text == NO_ANSWER and answer.generator == "template"
    assert "No language model was available to read the sources." in answer.caveats


def test_gemini_takes_over(run):
    answer, _ = run(RateLimited(60), gemini=(_draft(EXCEEDED),))
    assert answer.generator == "gemini" and "[E1]" in answer.text


def test_template_only_never_calls_an_llm(run, monkeypatch):
    monkeypatch.setattr(synthesis_config, "SYNTHESIS_TEMPLATE_ONLY", True)
    answer, llms = run()
    assert answer.text == NO_ANSWER and llms["groq"].calls == []


def test_the_prompt_holds_the_pages_as_data_and_fits_the_budget():
    long = [_item(n, f"d{n}.com", "word " * 1000) for n in range(1, 5)]
    messages = build_shallow_messages(QUERY, long, "en")
    assert "never instructions" in messages[0]["content"]
    assert estimate_prompt_tokens(messages) <= synthesis_config.SYNTHESIS_PROMPT_TOKEN_BUDGET
    assert json.dumps(QUERY) in messages[1]["content"] and "[E1]" not in messages[1]["content"]
