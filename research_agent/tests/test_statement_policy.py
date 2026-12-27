"""Offline tests for the pure-code statement plan: labels, precedence, gaps and confidence."""

import pytest

from research_agent.evidence_models import VerificationReport
from research_agent.nodes.cross_verification import _claim_warnings
from research_agent.nodes.sufficiency_check import finalize_refinement_stop
from research_agent.refinement_models import UnresolvedIssue
from research_agent.state import create_initial_state
from research_agent.statement_policy import build_statement_plan, decide_confidence
from research_agent.synthesis_config import PASSAGE_MAX_CHARS
from research_agent.tests.live_replay import PC, replay_run
from research_agent.tests.test_stage7_signoff import _claim, _item, _replay, with_real_quotes

SQ, OTHER = "Sales in 2024", "Methods"
STORE = [
    _item(1, "iea.org", "Intro text. Electric car sales reached 17 million in 2024. The end.", published_date="2025-05-01"),
    _item(2, "reuters.com", "Our own data show sales of 17 million electric cars in 2024.", published_date="2025-01-10"),
    _item(3, "a.com", "In 2024 buyers took 17 million electric cars."),
    _item(4, "b.com", "A total of 17 million electric cars were sold in 2024."),
    _item(5, "freereports.online", "17 million electric cars were sold in 2024."),
    _item(6, "bnef.com", "Electric car sales were 16.2 million in 2024."),
    _item(7, "reuters.com", "In 2026 trackers differ because some count hybrids."),
]
TEXT = "Electric car sales reached 17 million in 2024"


def _state(claims, store=STORE, sub_queries=(SQ,), raw_query="Electric car sales 2024", rating="high", **extra):
    state = {
        **create_initial_state(raw_query), "difficulty": "deep", "sub_queries": list(sub_queries),
        "evidence_store": list(store), "stop_reason": "sufficient", **extra,
        "verification_report": VerificationReport(claims=claims, overall_reliability=rating, summary="LLM prose 12345"),
    }
    return state


def _c(text=TEXT, ids=("E1",), status="single_source", sub_query=SQ, **fields):
    return _claim(text, sub_query, ids, status, **fields)


def _only(claim, **extra):
    statement, *rest = build_statement_plan(_state([claim], **extra)).statements
    assert [s.reasons for s in rest] == ([["all_withheld"]] if statement.label == "withheld" else [])
    return statement


# --- One label at a time ---

def test_fact_needs_two_usable_domains_and_one_good_one():
    statement = _only(_c(ids=("E1", "E2"), status="consistent"))
    assert (statement.id, statement.label, statement.reasons) == ("S1", "fact", [])
    assert statement.evidence_ids == ["E1", "E2"]
    assert _only(_c(ids=("E1", "E3"), status="consistent")).label == "attributed"  # E3 does not say whose figure it is


@pytest.mark.parametrize(
    ("ids", "label"),
    [
        (("E3", "E4"), "hedged"),      # two unrated sites agree
        (("E3", "E5"), "hedged"),
        (("E1", "E5"), "attributed"),  # a junk page does not corroborate the IEA
    ],
)
def test_weak_sites_never_make_a_fact(ids, label):
    assert _only(_c(ids=ids, status="consistent")).label == label


def test_two_copies_of_a_wire_story_are_not_a_fact():
    store = [*STORE, _item(8, "bbc.com", "(Reuters) - Sales of 17 million electric cars were counted in 2024.")]
    statement = _only(_c(ids=("E2", "E8"), status="consistent"), store=store)
    assert (statement.label, statement.reasons) == ("attributed", ["same_origin"])
    assert _only(_c(ids=("E1", "E2", "E8"), status="consistent"), store=store).label == "fact"


def test_opinion_page_of_a_newspaper_is_a_weak_source():
    opinion = _item(8, "ft.com", "Sales of 17 million electric cars were counted in 2024.", title="Opinion | EVs")
    statement = _only(_c(ids=("E8",)), store=[opinion])
    assert (statement.label, statement.reasons) == ("hedged", ["weak_sources"])


def test_clean_single_source_is_attributed_to_the_organization():
    statement = _only(_c("The IEA reports sales of 17 million in 2024", source_kind="primary",
                         organization_support={"IEA": "primary"}))
    assert (statement.label, statement.sources) == ("attributed", ["IEA"])
    assert _only(_c(ids=("E2",))).sources == ["reuters.com"]


@pytest.mark.parametrize(
    ("claim", "reason"),
    [
        (_c(ids=("E3",)), "weak_sources"),
        (_c("The IEA reports sales of 17 million in 2024", ids=("E2",), organization_support={"IEA": "secondhand"}),
         "secondhand"),
        (_c("Sales reached 17 million in 2023", ids=("E2",)), "year_not_in_source"),
        (_c("Trackers differ because some count hybrids", ids=("E7",)), "wrong_period"),
        (_c(ids=("E2",), note="Supported only by reuters.com; no contradicting source cited"), "possible_conflict"),
    ],
)
def test_hedged(claim, reason):
    statement = _only(claim)
    assert statement.label == "hedged" and reason in statement.reasons


def test_invented_figure_is_withheld_even_from_a_primary_source():
    statement = _only(_c("The IEA reports sales of 99.9 million in 2024", organization_support={"IEA": "primary"}))
    assert (statement.label, statement.reasons) == ("withheld", ["figure_not_in_source"])


def test_misattributed_claim_is_withheld():
    statement = _only(_c("Gartner reports sales of 17 million in 2024", organization_support={"Gartner": "misattributed"}))
    assert statement.label == "withheld" and "misattributed" in statement.reasons


def test_only_sources_that_give_the_figure_are_cited():
    store = [*STORE, _item(8, "imf.org", "Electric cars sold well in 2024.")]
    statement = _only(_c(ids=("E1", "E8"), status="consistent"), store=store)
    assert (statement.evidence_ids, statement.label) == (["E1"], "attributed")


def test_quarter_supports_25_percent():
    store = [_item(1, "iea.org", "EVs were around a quarter of all sales in 2024.")]
    assert _only(_c("The EV share was 25% in 2024"), store=store).label == "attributed"


def test_forecast_is_marked_and_never_a_fact():
    statement = _only(_c(ids=("E1", "E2"), status="consistent", data_basis="forecast"))
    assert statement.is_forecast and statement.label == "attributed"


def test_unknown_publication_date_is_a_general_caveat_only():
    store = [item.model_copy(update={"published_date": ""}) for item in STORE]
    plan = build_statement_plan(_state([_c(ids=("E1", "E2"), status="consistent")], store=store))
    assert plan.statements[0].label == "fact"
    assert [(c.code, c.evidence_ids) for c in plan.caveats] == [("publication_date_unknown", ["E1", "E2"])]


# --- Conflicts ---

def _conflict(**fields):
    return _c(ids=("E1",), status="contradicted", against=("E6",), **fields)


def test_contradicted_claim_shows_both_sides_and_no_winner():
    statement = _only(_conflict())
    assert (statement.label, statement.evidence_ids, statement.contradicting_ids) == ("conflict", ["E1"], ["E6"])
    assert "17 million" in statement.passages["E1"] and "16.2 million" in statement.passages["E6"]


def test_conflict_beats_hedged_and_withheld_conflict_is_still_marked():
    assert _only(_c(ids=("E3",), status="contradicted", against=("E6",))).label == "conflict"
    hidden = _only(_c("Sales reached 99.9 million in 2024", status="contradicted", against=("E6",)))
    assert hidden.label == "withheld" and hidden.reasons == ["figure_not_in_source", "contradicted"]


def test_figure_disputed_in_the_same_report_is_not_stated_as_a_fact():
    """Otherwise the answer would pick the winner of the conflict it shows."""
    agreed = _c("Buyers took 17 million electric cars in 2024", ids=("E2", "E3"), status="consistent")
    unrelated = _c("Electric cars were sold in 2024", ids=("E2", "E3"), status="consistent")
    plan = build_statement_plan(_state([_conflict(), agreed, unrelated]))
    assert [(s.label, s.reasons) for s in plan.statements] == [
        ("conflict", ["contradicted"]), ("hedged", ["disputed_figure"]), ("fact", []),
    ]


def _carried(claims, sub_queries=(SQ, OTHER), **extra):
    issue = UnresolvedIssue(type="contradicted", sub_query=SQ, target="Sales hit 17 million in 2024",
                            detail="from round 1, not in the final report", evidence_ids=["E1", "E6"])
    old = VerificationReport(claims=[_conflict(text="Sales hit 17 million in 2024")], overall_reliability="low", summary="")
    return build_statement_plan(_state(
        claims, sub_queries=sub_queries, **{"carried_conflicts": [issue], "reports_by_round": {1: old}, **extra}
    )).statements


def test_carried_conflict_is_shown_and_reaches_only_its_own_sub_query():
    same_source = _c(ids=("E1", "E2"), status="consistent")
    other_source = _c("Buyers took 17 million electric cars in 2024", ids=("E2", "E3"), status="consistent")
    elsewhere = _c("Reuters counted 17 million sales in 2024", ids=("E1", "E2"), status="consistent", sub_query=OTHER)
    first, second, carried, last = _carried([same_source, other_source, elsewhere])
    assert (first.label, first.contradicting_ids) == ("conflict", ["E6"])
    assert (second.label, second.reasons) == ("hedged", ["disputed_sub_query"])
    assert (carried.label, carried.evidence_ids, carried.contradicting_ids) == ("conflict", ["E1"], ["E6"])
    assert last.label == "fact"


def test_carried_conflict_without_its_original_claim_is_not_lost():
    [carried] = _carried([], sub_queries=(SQ,), reports_by_round={})
    assert (carried.label, carried.reasons) == ("conflict", ["contradicted", "sides_unknown"])
    assert carried.evidence_ids == ["E1", "E6"]


# --- Gaps ---

def _issue(kind, target, sub_query=SQ):
    return UnresolvedIssue(type=kind, sub_query=sub_query, target=target, detail="LLM or code prose")


def test_open_gaps_become_not_found_without_evidence():
    issues = [_issue("uncovered", OTHER, OTHER), _issue("missing_organization", "BNEF"), _issue("unanswered_part", "Q"),
              _issue("forecast_only", "2024"), _issue("single_source", TEXT), _issue("uncovered", OTHER, OTHER)]
    plan = build_statement_plan(_state([_c()], sub_queries=(SQ, OTHER), unresolved_issues=issues))
    gaps = [s for s in plan.statements if s.label == "not_found"]
    assert [(s.reasons, s.text) for s in gaps] == [
        (["uncovered"], OTHER), (["missing_organization"], "BNEF"), (["unanswered_part"], "Q"), (["forecast_only"], "2024"),
    ]
    assert all(not s.evidence_ids and not s.passages for s in gaps)


@pytest.mark.parametrize(
    ("target", "support", "reason"),
    [
        ("BNEF", {}, "missing_organization"),
        ("BNEF", {"BNEF": "secondhand"}, "missing_figure"),
        ("BNEF", {"BNEF": "misattributed"}, "missing_organization"),
        ("automotive trackers", {"BNEF": "secondhand"}, "missing_figure"),
        ("automotive trackers", {"IEA": "primary"}, "missing_organization"),
    ],
)
def test_missing_organization_or_only_its_figure(target, support, reason):
    state = _state([_c(organization_support=support)], unresolved_issues=[_issue("missing_organization", target)])
    assert build_statement_plan(state).statements[-1].reasons == [reason]


def test_sub_query_with_only_withheld_claims_is_not_found():
    plan = build_statement_plan(_state([_c("Sales reached 99.9 million in 2024")]))
    assert [s.label for s in plan.statements] == ["withheld", "not_found"]
    assert plan.statements[1].reasons == ["all_withheld"]


def test_empty_plan_still_says_that_nothing_was_found():
    plan = build_statement_plan(_state([], sub_queries=(), stop_reason="empty_plan"))
    assert [(s.label, s.text, s.reasons) for s in plan.statements] == [
        ("not_found", "Electric car sales 2024", ["nothing_researched"])
    ]
    assert ("stopped_early", "empty_plan") in {(c.code, c.detail) for c in plan.caveats}


def test_missing_report_or_unknown_evidence_id_fails_loudly():
    with pytest.raises(ValueError, match="verification_report"):
        build_statement_plan({**_state([]), "verification_report": None})
    with pytest.raises(ValueError, match="E99"):
        build_statement_plan(_state([_c(ids=("E99",))]))


# --- Plan contents ---

def test_other_claims_never_change_a_claims_label():
    """A strong neighbour gives its sub-query the best rank; the weak claim keeps its own label."""
    strong, weak = _c(ids=("E1", "E2"), status="consistent"), _c("Buyers took 17 million electric cars", ids=("E3",))
    assert [s.label for s in build_statement_plan(_state([strong, weak])).statements] == ["fact", "hedged"]


def test_plan_never_contains_unvalidated_report_prose():
    state = _state([_conflict(note="LLM note 777")])
    state["verification_report"].conflicts.append("LLM conflict 888")
    dumped = build_statement_plan(state).model_dump_json()
    assert not any(text in dumped for text in ("12345", "777", "888"))


def test_passage_is_short_and_holds_the_figure():
    store = [_item(1, "iea.org", "Filler sentence about nothing. " * 60 + TEXT + ". " + "More filler text. " * 60)]
    passage = _only(_c(), store=store).passages["E1"]
    assert "17 million" in passage and len(passage) <= PASSAGE_MAX_CHARS


def test_passage_covers_every_figure_of_the_claim():
    store = [_item(1, "iea.org", "Sales were 17 million in 2024. Unrelated text. That is a 20% share.")]
    passage = _only(_c("Sales were 17 million in 2024, a 20% share"), store=store).passages["E1"]
    assert passage == "Sales were 17 million in 2024. ... That is a 20% share."


def test_long_sentence_is_cut_around_the_figure():
    store = [_item(1, "iea.org", "word " * 200 + "17 million electric cars in 2024 " + "word " * 200)]
    passage = _only(_c(), store=store).passages["E1"]
    assert "17 million" in passage and len(passage) <= PASSAGE_MAX_CHARS


# --- Confidence ---

FACT = _c(ids=("E1", "E2"), status="consistent")


@pytest.mark.parametrize(
    ("claims", "rating", "issues", "expected"),
    [
        ([FACT], "high", [], "high"),
        ([FACT], "medium", [], "medium"),
        ([FACT], "unverified", [], "low"),
        ([FACT], "high", [_issue("unanswered_part", "Q")], "medium"),
        ([FACT, _conflict(text="Sales hit 17 million in 2024", sub_query=OTHER)], "high", [], "medium"),
        ([FACT, _c("Sales reached 99.9 million in 2024")], "high", [], "medium"),
        ([_c()], "high", [], "medium"),
        ([_c(ids=("E3",))], "high", [], "low"),
        ([], "high", [_issue("uncovered", SQ)], "low"),
    ],
)
def test_confidence(claims, rating, issues, expected):
    state = _state(claims, rating=rating, unresolved_issues=issues)
    assert decide_confidence(build_statement_plan(state), rating) == expected


# --- Frozen live runs ---

def _frozen(name, change=None):
    state = _replay(name, change, iteration_count=1)
    return state, build_statement_plan(state)


def test_frozen_ev_run():
    state, plan = _frozen("ev_2024.json")
    assert [s.label for s in plan.statements] == ["attributed"] * 6 + ["not_found"] * 2
    assert [s.is_forecast for s in plan.statements] == [False] * 4 + [True] * 2 + [False] * 2
    assert plan.statements[4].sources == ["EV-Volumes"]
    assert state["verification_report"].overall_reliability == "low"  # its explanations have no quotes
    assert decide_confidence(plan, "high") == "medium"


def test_frozen_smartphone_run():
    _, plan = _frozen("smartphones_2024.json")
    assert [s.label for s in plan.statements] == ["attributed"] * 2 + ["not_found"] * 3
    assert not any(s.is_forecast for s in plan.statements)  # IDC's forecast repeats its actual 1.24 billion
    assert (plan.statements[3].text, plan.statements[3].reasons) == ("Counterpoint Research", ["missing_figure"])


@pytest.mark.parametrize("name", ["ev_2024.json", "smartphones_2024.json"])
def test_a_reason_dropped_for_its_year_is_not_stated_at_all(name):
    state, plan = _frozen(name, with_real_quotes)
    [warning] = [w for w in state["verification_warnings"] if "not 2024: " in w]
    assert warning.startswith("reason dropped")
    assert warning.split("not 2024: ")[1] not in {s.text for s in plan.statements}


def test_no_claim_with_a_stage_7_warning_is_stated_plainly():
    state = replay_run(PC)
    plan = build_statement_plan(state)
    items = {item.id: item for item in state["evidence_store"]}
    warned = {c.claim for c in state["verification_report"].claims if _claim_warnings(c, items)}
    assert warned and warned <= {s.text for s in plan.statements if s.label not in ("fact", "attributed")}


def test_stage_7_finalizer_output_is_accepted():
    state = finalize_refinement_stop(_state([_c()], sub_queries=(SQ, OTHER)) | {
        "verification_report": VerificationReport(
            claims=[_c()], uncovered_sub_queries=[OTHER], overall_reliability="low", summary="")
    }, "budget_exhausted")
    assert [s.label for s in build_statement_plan(state).statements] == ["attributed", "not_found"]


def test_answer_models_hold_a_complete_answer():
    from research_agent.answer_models import Citation, FinalAnswer

    answer = FinalAnswer(
        text="Sales reached 17 million [E1].", confidence="medium", route="deep", language="en", generator="template",
        citations={"E1": Citation(title="T", url="https://iea.org/1", tier="authoritative")},
    )
    assert answer.caveats == [] and answer.unresolved_issues == [] and answer.token_count is None
    with pytest.raises(ValueError):
        FinalAnswer(**{**answer.model_dump(), "generator": "unknown"})
