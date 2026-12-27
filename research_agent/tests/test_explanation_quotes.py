"""Offline tests: a reason is kept only with a passage found on the cited page, for every organization."""

import copy

import pytest

from research_agent.answer_template import render_answer, template_draft
from research_agent.evidence_models import Claim, EvidenceItem, Quote, VerificationReport
from research_agent.explanation_quotes import gives_reason, is_on_page, verified_quotes
from research_agent.nodes.sufficiency_check import merge_reports, sufficiency_check
from research_agent.statement_policy import build_statement_plan
from research_agent.tests.live_replay import EV_SECOND, PC, load_run, replay_run, verify_round
from research_agent.tests.test_stage7_signoff import _LLM, _state
from research_agent.nodes.cross_verification import cross_verification

IEA_TEXT = "The IEA total differs because it counts battery electric and plug-in hybrid cars, using national registration data. Data for 2024."
RHO_TEXT = "Our monthly database also covers light-duty vans. Global sales were 17.1 million in 2024."
RAW = "Compare global electric vehicle sales in 2024 as reported by the IEA and Rho Motion, and explain any difference."
SUB = "why IEA and Rho Motion figures differ"
REASON = "The IEA counts cars from registration data, while Rho Motion also includes light-duty vans."
QUOTES = [("E1", "The IEA total differs because it counts battery electric and plug-in hybrid cars"), ("E2", "Our monthly database also covers light-duty vans.")]


def _item(item_id, domain, content):
    url = f"https://{domain}/{item_id}"
    return EvidenceItem(
        id=item_id, url=url, normalized_url=url, domain=domain, title="Page", content=content,
        rank=int(item_id[1:]), retrieved_at="now", matched_sub_queries=[SUB],
    )


STORE = [_item("E1", "iea.org", IEA_TEXT), _item("E2", "rhomotion.com", RHO_TEXT), _item("E3", "blog.example", IEA_TEXT)]


def _claim(quotes=QUOTES, text=REASON, ids=("E1", "E2"), answer_type="explanation", **extra):
    return Claim(**{
        "claim": text, "sub_query": SUB, "supporting_ids": list(ids), "status": "single_source", "note": "",
        "answer_type": answer_type, "quotes": [{"evidence_id": e, "text": t} for e, t in quotes], **extra,
    })


def _report(*claims):
    return VerificationReport(claims=list(claims), overall_reliability="medium", summary="")


def _verify(*claims, store=STORE):
    return cross_verification(_state(store, RAW, (SUB,)), llm=_LLM(_report(*claims)), selected_items=store)


@pytest.mark.parametrize("quote", [
    "Our monthly database also covers light-duty vans",
    "Our  monthly\ndatabase, also covers \u201clight\u2011duty\u201d vans!",
])
def test_only_spaces_and_punctuation_may_differ(quote):
    assert is_on_page(quote, RHO_TEXT)


@pytest.mark.parametrize("quote", [
    "our monthly database also covers light-duty vans",  # another capital letter
    "Our monthly database also covers heavy vans",
    "Our monthly database covers light-duty vans",  # a word left out
    "monthly database also covers light-duty van",  # half a word
    "light-duty vans",  # too short to support a reason
    "",
])
def test_changed_or_tiny_quotes_are_refused(quote):
    assert not is_on_page(quote, RHO_TEXT)


@pytest.mark.parametrize("page", ["sales grew by [...] five percent in total", "sales grew by ... five percent in total"])
def test_a_quote_cannot_join_text_from_two_sides_of_a_cut(page):
    assert not is_on_page("sales grew by five percent", page)


def test_a_minus_sign_is_not_punctuation():
    assert not is_on_page("sales changed by 5% last year", "sales changed by -5% last year")


@pytest.mark.parametrize(("text", "expected"), [
    ("The difference stems from different definitions.", True),
    ("IDC's total is 0.1 million higher because it counts workstations.", True),
    ("IDC and Gartner use different methods, leading to differing totals.", True),
    ("Sales are due to reach 17 million in 2024.", False),
    ("Rho Motion reported that 17.1 million vehicles were sold in 2024.", False),
])
def test_reasons_are_recognized_whatever_their_label(text, expected):
    assert gives_reason(_claim((), text, answer_type="unknown")) is expected


def test_a_reason_with_a_real_quote_for_each_organization_is_kept():
    claim, = _verify(_claim())["verification_report"].claims
    assert claim.answer_type == "explanation"
    assert [q.evidence_id for q in claim.quotes] == ["E1", "E2"]


@pytest.mark.parametrize("quotes", [
    (),
    QUOTES[:1],  # nothing for Rho Motion
    [("E1", "The IEA uses many sources and projections"), QUOTES[1]],  # invented
    [("E2", QUOTES[0][1]), QUOTES[1]],  # real, but on another page
    [("E3", QUOTES[0][1]), QUOTES[1]],  # on a page the claim does not cite
    [QUOTES[0], ("E1", "using national registration data")],  # an IEA passage says nothing about Rho Motion
])
def test_otherwise_the_reason_is_dropped_with_a_warning(quotes):
    report = _verify(_claim(quotes))["verification_report"]
    assert report.claims == []
    assert any("no verified quote" in w and REASON in w for w in report.warnings)


def test_a_relabelled_reason_does_not_escape_the_check():
    assert _verify(_claim((), "Totals differ because Rho Motion includes vans.", ("E2",), "figure"))["verification_report"].claims == []


def test_another_site_must_name_the_organization_in_the_quote():
    items = {item.id: item for item in STORE}
    pages = {item.id: item.content for item in STORE}
    named = _claim([("E3", QUOTES[0][1])], "The IEA counts registrations.", ("E3",))
    unnamed = _claim([("E3", "using national registration data")], "The IEA counts registrations.", ("E3",))
    assert verified_quotes(named, items, pages, ["IEA"]) == [Quote(evidence_id="E3", text=QUOTES[0][1])]
    assert verified_quotes(unnamed, items, pages, ["IEA"]) == []


def test_a_reason_that_names_nobody_needs_quotes_for_the_organizations_asked_about():
    text = "Totals differ because definitions of light-duty vehicles vary."
    assert _verify(_claim(QUOTES[:1], text, ("E1",)))["verification_report"].claims == []
    assert len(_verify(_claim(QUOTES, text))["verification_report"].claims) == 1


def test_sources_without_a_quote_are_not_cited():
    claim, = _verify(_claim(ids=("E1", "E2", "E3")))["verification_report"].claims
    assert claim.supporting_ids == ["E1", "E2"]


def test_a_missing_or_malformed_quote_list_does_not_reject_the_report():
    assert _claim().model_copy() and Claim(**{**_claim().model_dump(), "quotes": None}).quotes == []
    assert Claim(**{**_claim().model_dump(), "quotes": ["text only"]}).quotes == []


def test_the_answer_cites_every_quoted_page_and_shows_the_quotes_to_the_writer():
    plan = build_statement_plan(sufficiency_check(_verify(_claim()), clock=lambda: 0.0))
    statement = plan.statements[0]
    assert statement.label == "attributed"
    assert statement.passages == {"E1": QUOTES[0][1], "E2": QUOTES[1][1]}


def test_a_low_tier_quote_is_cited_and_hedged_instead_of_silently_dropped():
    store = [_item("E1", "youtube.com", IEA_TEXT), STORE[1]]
    plan = build_statement_plan(sufficiency_check(_verify(_claim(), store=store), clock=lambda: 0.0))
    statement = plan.statements[0]
    assert sorted(statement.evidence_ids) == ["E1", "E2"]
    assert statement.label == "hedged" and "weak_sources" in statement.reasons


def test_the_merge_does_not_add_back_a_reason_without_quotes():
    figure = _claim((), "Rho Motion reported that 17.1 million vehicles were sold in 2024.", ("E2",), "figure")
    old = _report(_claim(()))
    merged, _ = merge_reports({0: old, 1: _report(figure)}, [SUB], raw_query=RAW)
    assert [c.claim for c in merged.claims] == [figure.claim]
    merged, _ = merge_reports({0: _report(_claim()), 1: _report(figure)}, [SUB], raw_query=RAW)
    assert len(merged.claims) == 2


@pytest.mark.parametrize(("run", "invented"), [(EV_SECOND, "multiple aggregated sources"), (PC, "different data collection methods")])
def test_the_live_runs_now_say_that_no_explanation_was_found(run, invented):
    state = replay_run(run)
    plan = build_statement_plan(state)
    answer = render_answer(plan, template_draft(plan, "en"), "en")
    assert invented not in answer
    assert "We could not confirm an explanation for the difference." in answer


def test_the_live_claim_stays_out_even_with_a_real_quote_for_only_one_side():
    run = load_run(EV_SECOND)
    response = copy.deepcopy(run["rounds"][0]["response"])
    claim = next(c for c in response["claims"] if "stems from" in c["claim"])
    claim["quotes"] = [{"evidence_id": "E2", "text": "the leading electric vehicle (EV) research house"}]
    state, _ = verify_round(run, 0, response)
    assert not any("stems from" in c.claim for c in state["verification_report"].claims)


@pytest.mark.parametrize(("rho_text", "labels"), [
    (f"In 2024 {RHO_TEXT}", ["explanation"]),
    (f"In 2019 {RHO_TEXT}".replace("2024", "2019"), []),  # one half of the reason is about another year
])
def test_each_half_of_a_reason_must_fit_the_period(rho_text, labels):
    store = [STORE[0], _item("E2", "rhomotion.com", rho_text)]
    claims = _verify(_claim(), store=store)["verification_report"].claims
    assert [claim.answer_type for claim in claims] == labels
