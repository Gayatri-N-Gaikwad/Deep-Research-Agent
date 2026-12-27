"""Offline tests: an actual figure on a shown page of the organization itself is not passed over."""

import copy

import pytest

from research_agent.answer_template import render_answer, template_draft
from research_agent.missed_actuals import find_missed_actuals
from research_agent.nodes.sufficiency_check import sufficiency_check
from research_agent.statement_policy import build_statement_plan
from research_agent.evidence_models import Claim, EvidenceItem
from research_agent.tests.live_replay import EV_SECOND, load_run, verify_round

QUESTION = "Compare global electric vehicle sales in 2024 as reported by the IEA and Rho Motion."
FORECAST = "The IEA projected that electric car sales would reach around 17 million in 2024."


def _item(content, domain="iea.org", item_id="E1", published=""):
    url = f"https://{domain}/{item_id}"
    return EvidenceItem(
        id=item_id, url=url, normalized_url=url, domain=domain, title="Outlook", content=content,
        rank=1, retrieved_at="now", published_date=published,
    )


def _claim(text=FORECAST, basis="forecast", ids=("E9",)):
    return Claim(
        claim=text, sub_query="sales", supporting_ids=list(ids), status="single_source", note="",
        data_basis=basis, answer_type="figure",
    )


def _missed(content, claims=None, question=QUESTION, **item):
    page = _item(content, **item)
    return find_missed_actuals(claims or [_claim()], [(page, page.content)], question)


def test_an_actual_on_the_organizations_own_page_is_found():
    assert _missed("Electric car sales exceeded 17 million globally in 2024.") == {"IEA": ["E1"]}


@pytest.mark.parametrize("content", [
    "Electric car sales in 2024 are anticipated to be robust, with around 17 million units sold over the year.",
    "Global sales are expected to reach 17 million in 2024.",
    "Electric car sales exceeded 3 million in the first quarter of 2024.",
    "Electric car sales exceeded 14 million in 2023.",
    "Electric car sales rose by 25% in 2024.",  # the forecast claim is a count, not a growth rate
    "Battery factories produced 17 million packs in 2024.",
])
def test_other_sentences_are_not_taken_for_the_missing_actual(content):
    assert _missed(content) == {}


def test_only_the_organizations_own_pages_count():
    assert _missed("Electric car sales exceeded 17 million in 2024, says the IEA.", domain="news.example") == {}


def test_a_page_published_before_the_year_ended_cannot_state_the_actual():
    assert _missed("Electric car sales exceeded 17 million in 2024.", published="2024-04-23") == {}


def test_nothing_is_missed_when_an_actual_is_claimed_or_forecasts_are_wanted():
    content = "Electric car sales exceeded 17 million globally in 2024."
    actual = _claim("The IEA reported that electric car sales exceeded 17 million in 2024.", "actual", ("E1",))
    assert _missed(content, [_claim(), actual]) == {}
    assert _missed(content, question="What did the IEA forecast for electric vehicle sales in 2024?") == {}


def test_another_organizations_actual_does_not_stand_in():
    rho = _claim("Rho Motion reported that 17.1 million electric vehicles were sold in 2024.", "actual", ("E2",))
    assert _missed("Electric car sales exceeded 17 million globally in 2024.", [_claim(), rho]) == {"IEA": ["E1"]}


def _saved_response():
    return copy.deepcopy(load_run(EV_SECOND)["rounds"][1]["response"])


def _corrected_response():
    response = _saved_response()
    response["claims"][0].update(
        claim="The IEA reported that global electric car sales exceeded 17 million in 2024.",
        supporting_ids=["E15"], data_basis="actual", note="",
    )
    return response


def test_the_live_run_is_retried_once_and_told_which_page_to_read():
    state, llm = verify_round(load_run(EV_SECOND), 1, _saved_response(), _corrected_response())
    assert len(llm.calls) == 2
    instruction = llm.calls[1][-1]["content"]
    assert "E15" in instruction and "IEA" in instruction and "2024" in instruction
    claims = state["verification_report"].claims
    assert any(c.supporting_ids == ["E15"] and c.data_basis == "actual" for c in claims)


def test_a_second_miss_is_not_retried_and_the_answer_does_not_say_only_forecasts():
    state, llm = verify_round(load_run(EV_SECOND), 1, _saved_response(), _saved_response())
    assert len(llm.calls) == 2
    report = state["verification_report"]
    assert any("IEA" in w and "E15" in w and "no claim gives it" in w for w in report.warnings)
    plan = build_statement_plan(sufficiency_check(state, clock=lambda: 0.0))
    answer = render_answer(plan, template_draft(plan, "en"), "en")
    assert "We could not confirm an actual figure for 2024." in answer
    assert "only forecasts" not in answer


def test_a_retry_that_loses_a_covered_sub_query_does_not_replace_the_first_response():
    worse = _saved_response()
    worse["claims"] = worse["claims"][:1]
    state, _ = verify_round(load_run(EV_SECOND), 1, _saved_response(), worse)
    assert any("17.1 million" in c.claim for c in state["verification_report"].claims)


def test_a_failed_retry_keeps_the_first_response():
    state, llm = verify_round(load_run(EV_SECOND), 1, _saved_response())  # the second call raises
    assert len(llm.calls) == 2
    # The third saved claim is an explanation without quotes, so only the two figures stay.
    assert [c.claim for c in state["verification_report"].claims] == [c["claim"] for c in _saved_response()["claims"][:2]]


def test_the_first_round_without_an_actual_on_a_shown_page_is_not_retried():
    _, llm = verify_round(load_run(EV_SECOND), 0)
    assert len(llm.calls) == 1


def test_one_retry_covers_an_invalid_claim_and_a_missed_actual():
    first = _saved_response()
    first["claims"].append({**first["claims"][1], "claim": "Rho Motion reported 18 million.", "supporting_ids": ["E99"]})
    _, llm = verify_round(load_run(EV_SECOND), 1, first, _corrected_response())
    assert len(llm.calls) == 2
    instruction = llm.calls[1][-1]["content"]
    assert "E99" in instruction and "E15" in instruction
