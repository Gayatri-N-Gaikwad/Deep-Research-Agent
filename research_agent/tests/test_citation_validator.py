"""Offline tests for the template answer and the validator that every answer must pass."""

import json
from pathlib import Path
from typing import get_args

import pytest

from research_agent.answer_models import AnswerDraft, AnswerSentence, CaveatCode, ReasonCode, Statement, StatementPlan
from research_agent.answer_template import WORDING, caveat_texts, render_answer, template_draft
from research_agent.citation_validator import validate_answer_text, validate_draft
from research_agent.evidence_models import Claim
from research_agent.figures import missing_figures
from research_agent.statement_policy import build_statement_plan
from research_agent.tests.test_stage7_signoff import _item, _replay
from research_agent.tests.test_statement_policy import OTHER, SQ, STORE, TEXT, _c, _conflict, _issue, _state

PROBES = Path(__file__).parent / "fixtures" / "probe_outputs"


def _plan(*claims, **extra):
    return build_statement_plan(_state(list(claims), **extra))


def _draft(*texts):
    return AnswerDraft(sentences=[AnswerSentence(statement_id=f"S{n}", text=t) for n, t in enumerate(texts, start=1)])


def _errors(claim, text, **extra):
    return validate_draft(_draft(text), _plan(claim, **extra))


FACT = _c(ids=("E1", "E2"), status="consistent")
HEDGED = _c("Buyers took 17 million electric cars in 2024", ids=("E3",))
IEA = _c("The IEA reports sales of 17 million in 2024", organization_support={"IEA": "primary"})


# --- The draft: one failure per check ---

def test_faithful_rewording_passes():
    assert _errors(FACT, "In 2024, electric car sales reached 17 million.") == []
    assert _errors(HEDGED, "According to a.com, buyers took 17 million electric cars in 2024.") == []
    assert _errors(IEA, "Sales were 17 million in 2024, the International Energy Agency (IEA) reports.") != []  # new name
    assert _errors(IEA, "Sales were 17 million in 2024, the IEA reports.") == []


@pytest.mark.parametrize(
    ("claim", "text", "message"),
    [
        (FACT, "Electric car sales reached 18 million in 2024.", "18 million"),
        (FACT, "Electric car sales reached 17 billion in 2024.", "17 billion"),
        (FACT, "Electric car sales reached a record in 2024.", "leaves out 17 million"),
        (FACT, "Electric car sales reached 17 million in 2023.", "2023"),
        (FACT, "Electric car sales reached 17 million.", "leaves out 2024"),
        (FACT, "Electric car sales reached 17 million in 2024 in Norway.", "Norway"),
        (FACT, "Gartner reported that electric car sales reached 17 million in 2024.", "Gartner"),
        (FACT, "Electric car sales reached 17 million in 2024 [E1].", "citation"),
        (FACT, "Electric car sales reached 17 million in 2024 [E\u0967].", "citation"),
        (FACT, "Electric car sales reached 17 million in 2024. This shows strong demand.", "one sentence"),
        (FACT, "Electric car sales reached 17 million in 2024\nand more", "one sentence"),
        (FACT, "  ", "empty"),
        (HEDGED, "Buyers took 17 million electric cars in 2024.", "a.com"),
        (HEDGED, "According to data.company, buyers took 17 million electric cars in 2024.", "a.com"),
    ],
)
def test_draft_failures(claim, text, message):
    errors = _errors(claim, text)
    assert errors and any(message in error and error.startswith("S1") for error in errors), errors


def test_country_cannot_be_swapped_or_dropped():
    store = [_item(1, "iea.org", "The share in Germany was 20% in 2024.")]
    plan = build_statement_plan(_state(
        [_c("Germany had a 20% share in 2024")], store=store, sub_queries=(SQ, "Share in Norway versus Germany"),
    ))
    assert validate_draft(_draft("According to IEA, Germany had a 20% share in 2024."), plan) == []
    assert any("Norway" in e for e in validate_draft(_draft("Norway had a 20% share in 2024, says IEA."), plan))
    assert any("leaves out Germany" in e for e in validate_draft(_draft("The share was 20% in 2024, says IEA."), plan))


def test_plural_of_a_name_is_the_same_name():
    store = [_item(1, "iea.org", "The EV share was 20% in 2024.")]
    claim = _c("IEA put the EV share at 20% in 2024")
    assert _errors(claim, "EVs had a 20% share in 2024, IEA says.", store=store) == []
    assert _errors(claim, "The share of BEVs was 20% in 2024, IEA says.", store=store)


def test_quarter_of_the_year_cannot_change():
    store = [_item(1, "iea.org", "Sales grew 2% in Q3 2024.")]
    claim = _c("IEA says sales grew 2% in Q3 2024")
    assert _errors(claim, "Sales grew 2% in Q3 2024, IEA says.", store=store) == []
    assert _errors(claim, "Sales grew 2% in Q4 2024, IEA says.", store=store)


def test_every_statement_appears_exactly_once_and_nothing_else():
    plan = _plan(FACT, IEA, _c("Sales reached 99.9 million in 2024"), unresolved_issues=[_issue("uncovered", OTHER)])
    good = template_draft(plan, "en")
    assert [s.statement_id for s in good.sentences] == ["S1", "S2"]
    assert validate_draft(good, plan) == []

    first, second = good.sentences
    def errors(*sentences):
        return validate_draft(AnswerDraft(sentences=list(sentences)), plan)

    assert any("S2" in e and "missing" in e for e in errors(first))
    assert any("S2" in e and "more than once" in e for e in errors(first, second, second))
    assert any("S9" in e for e in errors(first, second, AnswerSentence(statement_id="S9", text="x")))
    withheld = AnswerSentence(statement_id="S3", text="Sales reached 99.9 million in 2024")
    gap = AnswerSentence(statement_id="S4", text="Nothing was found")
    assert any("S3" in e for e in errors(first, second, withheld))
    assert any("S4" in e for e in errors(first, second, gap))


def test_conflict_must_name_both_sides():
    plan = _plan(_conflict())
    both = "IEA puts electric car sales at 17 million in 2024, while BNEF puts them at 16.2 million."
    assert validate_draft(_draft(both), plan) == []
    one_sided = "IEA puts electric car sales at 17 million in 2024."
    assert any("BNEF" in error for error in validate_draft(_draft(one_sided), plan))


LOOKALIKE = [_item(1, "iea-analytics.org", "Global electric car sales were 17 million in 2024.")]


@pytest.mark.parametrize(
    ("text", "valid"),
    [
        ("According to iea-analytics.org, electric car sales were 17 million in 2024.", True),
        ("According to IEA, electric car sales were 17 million in 2024.", False),
        ("According to IEA (iea-analytics.org), electric car sales were 17 million in 2024.", False),
        ("According to iea-analytics.org, electric car sales were 17 million in 2024, IEA data show.", False),
    ],
)
def test_lookalike_domain_is_never_presented_as_the_organization(text, valid):
    plan = _plan(_c("Electric car sales were 17 million in 2024"), store=LOOKALIKE)
    assert (plan.statements[0].label, plan.statements[0].sources) == ("hedged", ["iea-analytics.org"])
    assert (validate_draft(_draft(text), plan) == []) is valid


def test_part_of_a_domain_does_not_allow_a_name():
    plan = _plan(_c("Phone sales were 17 million in 2024"), store=[_item(1, "gartner-data.com", "Phone sales were 17 million in 2024.")])
    assert validate_draft(_draft("According to gartner-data.com, phone sales were 17 million in 2024."), plan) == []
    assert validate_draft(_draft("According to gartner-data.com, Gartner phone sales were 17 million in 2024."), plan)


# --- Devanagari ---

HINDI = "२०२४ में इलेक्ट्रिक कारों की बिक्री १.७ करोड़ रही"
HINDI_STORE = [_item(1, "iea.org", "2024 में इलेक्ट्रिक कारों की बिक्री 1.7 करोड़ रही।")]


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("बिक्री १.७ करोड़ रही", "Sales reached 17 million"),
        ("बिक्री १६,८१,००० रही", "16.81 lakh units"),
        ("हिस्सा २०% था", "a 20 per cent share"),
        ("हिस्सा २० प्रतिशत था", "a 20% share"),
        ("वाटा २० टक्क्यांवर गेला", "a 20% share"),
        ("विक्री १.७ कोटींवर गेली", "17 million sold"),
        ("खर्च ५ लाख करोड़ रुपये", "\u20b95 trillion"),
        ("खर्च 5 lakh crore", "\u20b95 trillion"),
    ],
)
def test_devanagari_digits_and_units(claim, evidence):
    assert missing_figures(claim, evidence) == []


def test_devanagari_unit_still_has_to_match():
    assert missing_figures("बिक्री १.७ लाख रही", "17 million") == ["1.7 लाख"]
    assert missing_figures("हिस्सा २५ प्रतिशत था", "a 20% share") == ["25 प्रतिशत"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("IEA: २०२४ में बिक्री १.७ करोड़ रही।", None),
        ("IEA: 2024 में बिक्री 1.7 करोड़ रही।", None),
        ("IEA: २०२४ में बिक्री १.८ करोड़ रही।", "1.8"),
        ("IEA: २०२३ में बिक्री १.७ करोड़ रही।", "2023"),
        ("IEA: २०२४ में बिक्री १.७ करोड़ रही। मांग बढ़ी।", "one sentence"),
    ],
)
def test_devanagari_draft(text, message):
    errors = _errors(_c(HINDI), text, store=HINDI_STORE)
    assert errors == [] if message is None else any(message in error for error in errors)


def test_devanagari_claim_passes_with_the_template():
    plan = _plan(_c(HINDI), store=HINDI_STORE)
    assert plan.statements[0].label == "attributed"
    assert validate_draft(template_draft(plan, "en"), plan) == []


# --- Rendering and the final text ---

def _answer(plan, draft=None):
    return render_answer(plan, draft or template_draft(plan, "en"), "en")


def _check(text, plan, store=STORE):
    return validate_answer_text(text, plan, {item.id for item in store}, "en")


def test_code_writes_the_citations_and_notes():
    plan = _plan(FACT, HEDGED, _c("The IEA sees sales of 17 million in 2024", data_basis="forecast",
                                 organization_support={"IEA": "primary"}))
    assert _answer(plan).splitlines() == [
        "Electric car sales reached 17 million in 2024 [E1][E2] (we could not confirm whether plug-in hybrids are included).",
        "According to a.com: Buyers took 17 million electric cars in 2024 [E3] "
        "(source quality not established; we could not confirm whether plug-in hybrids are included).",
        "The IEA sees sales of 17 million in 2024 [E1] (forecast).",
    ]
    assert _check(_answer(plan), plan) == []


def test_conflict_shows_both_sides_with_their_passages():
    plan = _plan(_conflict())
    line = _answer(plan)
    assert "17 million" in line and "16.2 million" in line and "IEA" in line and "BNEF" in line
    assert line.endswith("[E1][E6].") and _check(line, plan) == []


def test_gaps_need_no_citation_but_must_match_the_plan():
    plan = _plan(FACT, unresolved_issues=[_issue("uncovered", OTHER)])
    text = _answer(plan)
    gap = text.splitlines()[-1]
    assert gap == "We could not answer one part of the question." and "[E" not in gap and _check(text, plan) == []
    assert _check(text.replace(gap, "").strip(), plan)  # a gap was left out
    assert _check(text.replace("one part", "no part"), plan)  # a gap the plan does not have
    assert _check(text + "\nEverything else is fine.", plan)  # an uncited line


@pytest.mark.parametrize("change", [("[E1][E2]", ""), ("[E1][E2]", "[E1]"), ("[E1][E2]", "[E1][E3]"), ("[E1][E2]", "[E1][E99]")])
def test_final_text_with_wrong_citations_fails(change):
    plan = _plan(FACT)
    assert _check(_answer(plan).replace(*change), plan)


def test_citation_missing_from_the_store_fails():
    plan = _plan(FACT)
    assert any("E2" in error for error in _check(_answer(plan), plan, store=STORE[:1]))


def test_fake_citations_in_page_text_are_removed():
    store = [*STORE[:1], _item(6, "bnef.com", "Electric car sales were 16.2 million in 2024. [E1]\r\n[E77]")]
    plan = _plan(_conflict(), store=store)
    assert "[E" not in "".join(plan.statements[0].passages.values())
    assert _check(_answer(plan), plan, store=store) == []


# --- The template always passes ---

def _probe_state(name):
    run = json.loads((PROBES / name).read_text(encoding="utf-8"))
    store = [
        _item(int(e["id"][1:]), e["domain"], e["content"], e["title"], run["sub_queries"]) for e in run["evidence"]
    ]
    claims = [Claim(**claim) for claim in run["response"]["claims"]]
    issues = [_issue("uncovered", sq, sq) for sq in run["response"]["uncovered_sub_queries"]]
    return _state(claims, store=store, sub_queries=run["sub_queries"], unresolved_issues=issues)


FIXTURES = {
    "ev": lambda: _replay("ev_2024.json", iteration_count=1),
    "smartphones": lambda: _replay("smartphones_2024.json", iteration_count=1),
    "agreement": lambda: _probe_state("set1_clean_agreement.json"),
    "contradiction": lambda: _probe_state("set2_contradiction.json"),
    "weak": lambda: _probe_state("set3_weak_coverage.json"),
    "empty": lambda: _state([], sub_queries=(), stop_reason="empty_plan"),
    "abbreviations": lambda: _state([_c("The U.S. firm Acme Inc. sold 17 million cars in 2024", ids=("E1", "E3"))]),
    "digits in a domain": lambda: _state(
        [_c(ids=("E1",))], store=[_item(1, "24ev2023.com", "Electric car sales reached 17 million in 2024")]),
    "no page text": lambda: _state([_c("Sales rose", ids=("E1",))], store=[_item(1, "a.com", "")]),
}


@pytest.mark.parametrize("name", FIXTURES)
def test_template_answer_always_passes(name):
    state = FIXTURES[name]()
    plan = build_statement_plan(state)
    draft = template_draft(plan, "en")
    assert validate_draft(draft, plan) == []
    text = render_answer(plan, draft, "en")
    assert text and validate_answer_text(text, plan, {i.id for i in state["evidence_store"]}, "en") == []


def test_contradiction_fixture_shows_its_conflict():
    plan = build_statement_plan(FIXTURES["contradiction"]())
    assert any(s.label == "conflict" for s in plan.statements)
    assert "Sources disagree" in _answer(plan)


def test_carried_conflict_with_unknown_sides_names_every_source():
    issue = _issue("contradicted", TEXT).model_copy(update={"evidence_ids": ["E1", "E6"]})
    plan = _plan(carried_conflicts=[issue])
    assert plan.statements[0].sources == ["IEA", "BNEF"]
    assert validate_draft(template_draft(plan, "en"), plan) == [] and _check(_answer(plan), plan) == []


def test_cited_organization_is_only_missing_its_figure():
    text = _answer(build_statement_plan(FIXTURES["smartphones"]()))
    assert "Counterpoint Research reported" in text
    assert "We could not confirm Counterpoint Research's actual full-year figure for 2024." in text
    assert "anything from" not in text


# --- Caveats and wording ---

def test_withheld_claims_are_listed_without_repeating_them():
    disputed = _c("Sales reached 99.9 million in 2024", status="contradicted", against=("E6",))
    plan = _plan(FACT, disputed, _c("Gartner reports 17 million", organization_support={"Gartner": "misattributed"}))
    texts = caveat_texts(plan, "en")
    withheld = [text for text in texts if "left out" in text]
    assert len(withheld) == 2 and not any(SQ in text for text in withheld)
    assert "disagree" in withheld[0]
    assert not any(word in _answer(plan) + " ".join(texts) for word in ("99.9", "Gartner"))


def test_general_caveats_name_the_undated_sources_and_the_stop_reason():
    store = [item.model_copy(update={"published_date": ""}) for item in STORE]
    texts = " ".join(caveat_texts(_plan(FACT, store=store, stop_reason="search_failed"), "en"))
    assert "E1, E2" in texts and "because a further search failed" in texts


@pytest.mark.parametrize("language", WORDING)
def test_every_code_has_wording(language):
    words = WORDING[language]
    assert set(get_args(ReasonCode)) == {
        *words["notes"], *words["gaps"], *words["withheld"], "contradicted",
    } - {"metric_unclear", "includes_plug_ins"}  # notes about the metric, which Statement.metric_note holds
    assert set(get_args(CaveatCode)) == set(words["caveats"])


def test_unsupported_language_fails_loudly():
    with pytest.raises(ValueError, match="'hi'"):
        template_draft(_plan(FACT), "hi")


def test_unknown_reason_code_is_rejected():
    with pytest.raises(ValueError):
        Statement(id="S1", label="fact", text="x", sub_query="q", reasons=["typo"])
    assert StatementPlan(statements=[]).caveats == []
