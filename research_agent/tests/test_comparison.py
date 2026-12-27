"""Offline tests: code writes a "which is higher" comparison from two checked figures that match."""

import pytest

from research_agent.answer_models import AnswerDraft, AnswerSentence
from research_agent.answer_template import caveat_texts, render_answer, template_draft
from research_agent.citation_validator import validate_answer_text, validate_draft
from research_agent.comparison import is_comparison, question_sides
from research_agent.electric_wording import electric_kind
from research_agent.explanation_quotes import gives_reason
from research_agent.figures import missing_figures
from research_agent.refinement_models import UnresolvedIssue
from research_agent.statement_policy import build_statement_plan
from research_agent.synthesis_prompt import build_synthesis_messages
from research_agent.tests.live_replay import NORWAY, replay_run
from research_agent.tests.test_stage7_signoff import _item
from research_agent.tests.test_statement_policy import _c, _state

QUESTION = "Which country had a higher EV share of new car sales in 2024, Norway or Germany?"
NO = "In 2024, electric vehicles accounted for 88.9% of new car sales in Norway."
DE = "In 2024, electric vehicles accounted for 13.5% of new car sales in Germany."
LLM_SAYS = "Norway's EV share of new car sales in 2024 was higher than Germany's."
NO_PAGE = "Fully electric vehicles accounted for 88.9% of new car sales in Norway in 2024."
DE_PAGE = "Battery-electric cars made up 13.5% of new car sales in Germany in 2024."
SQ = "s"


def _plan(no=NO, de=DE, no_page=NO_PAGE, de_page=DE_PAGE, question=QUESTION, extra=(), **changes):
    claims = [_c(no, ids=("E1",), sub_query=SQ, **changes), _c(de, ids=("E2",), sub_query=SQ), *extra]
    store = [_item(1, "reuters.com", no_page), _item(2, "bbc.com", de_page)]
    return build_statement_plan(_state(claims, store=store, raw_query=question, sub_queries=(SQ,)))


def _text(plan):
    text = render_answer(plan, template_draft(plan, "en"), "en")
    assert validate_draft(template_draft(plan, "en"), plan) == []
    assert validate_answer_text(text, plan, {"E1", "E2", "E5", "E6", "E9"}, "en") == []
    return text


# --- 1. A comparison is not an explanation ---

def test_the_quote_rule_does_not_apply_to_a_comparison():
    claim = _c(LLM_SAYS, answer_type="explanation")
    assert is_comparison(LLM_SAYS) and not gives_reason(claim, QUESTION)


@pytest.mark.parametrize(("text", "question"), [
    (LLM_SAYS, "Why was Norway's EV share higher than Germany's in 2024?"),
    ("Norway's share was higher than Germany's because of tax breaks.", QUESTION),
    ("Tax breaks explain the difference", QUESTION),
])
def test_reasons_still_need_quotes(text, question):
    assert gives_reason(_c(text, answer_type="explanation"), question)


@pytest.mark.parametrize("text", [
    "Norway sold more than 100,000 electric cars", "Sales in Norway were higher than in 2023", "The IEA counts vans",
])
def test_other_claims_are_not_comparisons_of_two_sides(text):
    assert not is_comparison(text)


# --- 2. Code writes it ---

def test_the_comparison_cites_both_sides_and_is_not_the_models_wording():
    plan = _plan(extra=[_c(LLM_SAYS, ids=("E1",), sub_query=SQ, answer_type="explanation")])
    line = _text(plan).splitlines()[-1]
    assert line == (
        "Based on these figures, Norway (88.9%) was higher than Germany (13.5%) in 2024, "
        "counting only battery-electric vehicles [E1][E2]."
    )
    assert LLM_SAYS not in [s.text for s in plan.statements]


def test_it_is_written_even_if_the_model_gave_no_comparison_and_names_the_larger_side_first():
    line = _text(_plan(question="Which had the lower EV share in 2024, Germany or Norway?")).splitlines()[-1]
    assert "Norway (88.9%) was higher than Germany (13.5%)" in line


def test_a_wrong_comparison_by_the_model_is_never_shown():
    wrong = _c("Germany's EV share in 2024 was higher than Norway's.", ids=("E1",), sub_query=SQ, answer_type="figure")
    text = _text(_plan(extra=[wrong]))
    assert "Germany's EV share" not in text and "Norway (88.9%) was higher than Germany" in text


def test_the_model_is_not_asked_to_word_it():
    plan = _plan()
    assert "Based on these figures" not in build_synthesis_messages(plan, "en")[1]["content"]
    sentences = [s for s in template_draft(plan, "en").sentences]
    changed = [AnswerSentence(statement_id=s.statement_id, text=s.text.replace("higher", "lower")) for s in sentences]
    assert any("comparison" in error for error in validate_draft(AnswerDraft(sentences=changed), plan))


def test_equal_figures():
    text = _text(_plan(de=DE.replace("13.5", "88.9"), de_page=DE_PAGE.replace("13.5", "88.9")))
    assert "Norway and Germany had the same figure (88.9%) in 2024" in text


def test_counts_are_compared_too():
    text = _text(_plan(
        no="IDC reported 262.7 million PC shipments in 2024", de="Gartner reported 245.3 million PC shipments in 2024",
        no_page="IDC: 262.7 million PC shipments in 2024.", de_page="Gartner: 245.3 million PC shipments in 2024.",
        question="Who reported higher PC shipments in 2024, IDC or Gartner?",
    ))
    assert "IDC (262.7 million) was higher than Gartner (245.3 million) in 2024 [E1][E2]" in text


GAP = "We could not compare Norway and Germany because "
YEARS = GAP + "the figures are not clearly for the same year."
MISMATCHES = {
    "years": (dict(de=DE.replace("2024", "2023"), de_page=DE_PAGE.replace("2024", "2023")), YEARS),
    "no year": (dict(de="Electric vehicles accounted for 13.5% of new car sales in Germany"), YEARS),
    "part of a year": (dict(de=DE.replace("In 2024", "In the first half of 2024")), YEARS),
    "units": (dict(de="In 2024, 380,609 electric cars were sold in Germany", de_page="380,609 battery-electric cars were sold in Germany in 2024."),
              GAP + "the figures have different units."),
    "currencies": (dict(no="Norway's exports were worth $5 billion in 2024", no_page="Norway's exports were worth $5 billion in 2024.",
                        de="Germany's exports were worth \u20ac9 billion in 2024", de_page="Germany's exports were worth \u20ac9 billion in 2024."),
                   GAP + "the figures have different units."),
    "metrics": (dict(de="In 2024, electric vehicles accounted for 13.5% of car production in Germany",
                     de_page="Battery-electric cars made up 13.5% of car production in Germany in 2024."), GAP + "the sources measure different things."),
    "plug-ins on one side": (dict(de_page="Electric cars, including plug-in hybrids, made up 13.5% of new car sales in Germany in 2024."),
                             GAP + "the sources measure different things."),
    "unclear on one side": (dict(de_page="Electric cars made up 13.5% of new car sales in Germany in 2024."),
                            GAP + "it is not clear whether both figures include plug-in hybrids."),
    "a decline": (dict(no="In 2024, sales in Norway grew 5%", no_page="In 2024, sales in Norway grew 5%.",
                       de="In 2024, sales in Germany fell 27%", de_page="In 2024, sales in Germany fell 27%."), GAP + "the sources measure different things."),
    "a figure that fails its check": (dict(de_page="Nothing here."), "We could not compare Norway and Germany because we could not confirm a figure for Germany."),
}


@pytest.mark.parametrize(("changes", "expected"), MISMATCHES.values(), ids=MISMATCHES)
def test_figures_that_do_not_match_are_not_compared_and_the_answer_says_why(changes, expected):
    text = _text(_plan(**changes))
    assert expected in text.splitlines() and "Based on these figures" not in text


def test_forecasts_are_not_compared():
    assert "could not confirm a figure for Norway" in _text(_plan(data_basis="forecast"))


def test_two_matching_pairs_that_disagree_are_not_compared():
    other = _c(DE.replace("13.5", "95"), ids=("E2",), sub_query=SQ)
    text = _text(_plan(de_page=f"{DE_PAGE} {DE_PAGE.replace('13.5', '95')}", extra=[other]))
    assert GAP + "the sources give conflicting figures." in text


def test_a_model_comparison_whose_sides_are_unclear_is_left_out_and_mentioned():
    claim = _c("Tesla sold more cars in Norway than Volkswagen", ids=("E1",), sub_query=SQ)
    plan = _plan(question="What were EV sales in 2024?", extra=[claim])
    assert "Tesla" not in _text(plan)
    assert "We left out a comparison because we could not check it against two matching figures." in caveat_texts(plan, "en")


@pytest.mark.parametrize(("question", "sides"), [
    (QUESTION, ("Norway", "Germany")),
    ("Did Norway have a higher EV share than Germany in 2024?", ("Norway", "Germany")),
    ("Is the GDP of South Korea larger than that of the United Kingdom?", ("South Korea", "United Kingdom")),
    ("Compare PC shipments in 2024 as reported by IDC and Gartner, and explain any difference.", ()),
    ("What are the most popular apps in India and China?", ()),
    ("Which country had the highest EV share in 2024?", ()),
])
def test_sides_of_a_question(question, sides):
    assert question_sides(question) == sides


# --- 3. Wording of the metric ---

@pytest.mark.parametrize(("text", "kind"), [
    ("Fully electric vehicles", "battery"), ("BEV sales", "battery"), ("battery-electric cars", "battery"),
    ("cars powered by battery only", "battery"), ("electric cars, excluding plug-in hybrids", "battery"),
    ("electric cars, including plug-in hybrids", "plug_in"), ("BEV 13.5%, PHEV 6.8%", "unclear"),
    ("electric vehicles", "unclear"), ("petrol cars and electricity", None),
])
def test_kind_of_electric_vehicle(text, kind):
    assert electric_kind(text) == kind


def test_the_sources_wording_is_kept():
    text = _text(_plan())
    assert "In 2024, fully electric vehicles accounted for 88.9%" in text
    assert "In 2024, battery-electric vehicles accounted for 13.5%" in text


def test_the_model_may_not_drop_or_add_it():
    plan = _plan()
    texts = {s.statement_id: s.text for s in template_draft(plan, "en").sentences}
    draft = AnswerDraft(sentences=[AnswerSentence(statement_id=k, text=t.replace("fully electric", "electric")) for k, t in texts.items()])
    assert any("battery-electric" in error for error in validate_draft(draft, plan))


def test_an_unclear_metric_is_marked_without_changing_the_label():
    plan = _plan(no_page=NO_PAGE.replace("Fully electric", "Electric"))
    assert plan.statements[0].label == "attributed"
    assert "we could not confirm whether plug-in hybrids are included" in _text(plan)


def test_included_plug_in_hybrids_are_mentioned():
    assert "includes plug-in hybrids" in _text(_plan(no_page=NO_PAGE.replace("Fully electric vehicles", "Electric vehicles, plug-in hybrids included,")))


@pytest.mark.parametrize(("page", "missing"), [
    ("88,9 percent of sales", []), ("88,9% of sales", []), ("lines 88,9 and 10", ["88.9%"]), ("88,900 percent", ["88.9%"]),
])
def test_a_decimal_comma_is_read_when_a_unit_follows(page, missing):
    assert missing_figures("88.9%", page) == missing


def test_the_wording_comes_from_the_sentence_about_the_claim_not_from_another_with_the_same_figure():
    page = (
        "About one in five new cars sold on the European market was electric in 2024. "
        "In the United Kingdom, carmakers complied with a battery electric car sales share of close to 20%."
    )
    claim = "One in five new cars sold on the European market in 2024 was electric"
    first = _plan(no=claim, no_page=page).statements[0]
    assert first.text == claim and first.metric_note == "metric_unclear"


def _norway_with_two_pages(second_page):
    claim = _c(NO, ids=("E1", "E2"), sub_query=SQ, status="consistent")
    store = [_item(1, "reuters.com", NO_PAGE), _item(2, "bbc.com", second_page)]
    return build_statement_plan(_state([claim], store=store, raw_query="Norway EV share 2024?", sub_queries=(SQ,))).statements[0]


def test_only_pages_with_that_wording_are_cited_and_counted_for_it():
    vague = _norway_with_two_pages("Electric cars took 88.9% of new car sales in Norway in 2024, officials in Oslo said.")
    assert (vague.label, vague.evidence_ids) == ("attributed", ["E1"])
    clear = _norway_with_two_pages("Battery-electric cars took 88.9% of new car sales in Norway in 2024, officials in Oslo said.")
    assert clear.evidence_ids == ["E1", "E2"]


def test_a_battery_electric_claim_is_withheld_when_the_source_includes_plug_in_hybrids():
    plan = _plan(no=NO.replace("electric vehicles", "battery-electric vehicles"),
                 no_page=NO_PAGE.replace("Fully electric vehicles", "Electric vehicles, plug-in hybrids included,"))
    assert (plan.statements[0].label, plan.statements[0].reasons) == ("withheld", ["figure_not_in_source"])


def test_a_part_with_only_an_unchecked_comparison_is_still_reported_as_unanswered():
    claim = _c("Tesla sold more cars than Volkswagen", ids=("E1",), sub_query="Tesla and Volkswagen sales")
    state = _state([claim], store=[_item(1, "reuters.com", "Tesla news.")], raw_query="Car sales?", sub_queries=(claim.sub_query,))
    assert [(s.label, s.reasons) for s in build_statement_plan(state).statements] == [
        ("withheld", ["comparison_unchecked"]), ("not_found", ["all_withheld"]),
    ]


@pytest.mark.parametrize(("question", "part", "is_gap"), [
    (QUESTION, "comparative EV market share Norway versus Germany 2024", False),
    (QUESTION, "EV incentives Norway versus Germany 2024", True),
    ("Which had a higher EV share in 2024, Norway or Germany, and why?", "why EV share higher Norway Germany 2024", True),
    ("Which had a higher EV share in 2024, Norway or Germany, and why?", "EV share Norway versus Germany 2024", False),
])
def test_only_a_part_that_asks_for_the_same_comparison_is_answered_by_it(question, part, is_gap):
    claims = [_c(NO, ids=("E1",), sub_query=SQ), _c(DE, ids=("E2",), sub_query=SQ)]
    state = _state(claims, store=[_item(1, "reuters.com", NO_PAGE), _item(2, "bbc.com", DE_PAGE)], raw_query=question,
                   sub_queries=(SQ, part))
    state["unresolved_issues"] = [UnresolvedIssue(type="uncovered", target=part, sub_query=part, detail="")]
    plan = build_statement_plan(state)
    assert "comparison" in [s.label for s in plan.statements]
    assert ("uncovered" in [r for s in plan.statements for r in s.reasons]) == is_gap


# --- The live run ---

def test_the_live_run_now_answers_the_question():
    state = replay_run(NORWAY)
    lines = _text(build_statement_plan(state)).splitlines()
    assert "fully electric vehicles accounted for 88.9%" in lines[0] and "[E5]" in lines[0]
    assert "battery-electric vehicles accounted for 13.5%" in lines[1]
    assert lines[2].startswith("Based on these figures, Norway (88.9%) was higher than Germany (13.5%) in 2024")
    assert "[E5]" in lines[2] and "[E2]" in lines[2] and "source quality not established" in lines[2]
    assert not any("We could not answer" in line for line in lines)
