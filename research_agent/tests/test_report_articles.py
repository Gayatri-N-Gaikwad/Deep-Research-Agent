"""Offline tests: an article about one organization's report is a second-hand source for its figures."""

import json
from pathlib import Path

import pytest

from research_agent.answer_template import render_answer, template_draft
from research_agent.evidence_models import EvidenceItem
from research_agent.nodes.cross_verification import _organization_support, _set_source_kinds
from research_agent.statement_policy import build_statement_plan
from research_agent.tests.test_stage7_signoff import _item
from research_agent.tests.test_statement_policy import _c, _state

RUN = json.loads(
    (Path(__file__).parent / "fixtures" / "live_runs" / "iea_rho_motion_2024.json").read_text(encoding="utf-8")
)
CLAIM = "The IEA reported that global electric vehicle sales exceeded 17 million units in 2024."  # the live run's
TITLE = "Global EV sales to exceed 20 million - IEA"
CREDIT = "This is according to a report by the International Energy Agency on Wednesday. "
FIGURE = "While global sales exceeded 17 million in 2024, their share passed 20 per cent. "


def _support(text=CREDIT + FIGURE, title=TITLE, claim=CLAIM):
    return _organization_support(_c(claim), {"E1": _item(1, "news.example", text, title)}, {})["IEA"]


def _live_item():
    item = next(item for item in RUN["evidence"] if item["id"] == "E17")
    return EvidenceItem(**item, normalized_url=item["url"], retrieved_at="now")


def test_live_article_about_the_ieas_report_is_secondhand_only():
    items = {"E17": _live_item()}
    claim = _set_source_kinds([_c(CLAIM, ids=("E17",), data_basis="actual")], items)[0]
    support = _organization_support(claim, items, {})
    assert support == {"IEA": "secondhand"}
    assert (claim.source_kind, claim.primary_item_id) == ("secondary", None)


@pytest.mark.parametrize("extra", [(), ("E2",)])
def test_it_is_worded_according_to_the_article_and_never_a_plain_fact(extra):
    """Even a second, reputable source for the figure does not make the IEA's statement a fact."""
    items = [_live_item(), _item(2, "reuters.com", "Sales exceeded 17 million in 2024.")]
    by_id = {item.id: item for item in items}
    ids = ("E17", *extra)
    claim = _c(CLAIM, ids=ids, status="consistent" if extra else "single_source", data_basis="actual")
    claim = claim.model_copy(update={"organization_support": _organization_support(claim, by_id, {})})
    plan = build_statement_plan(_state([claim], store=items))
    statement = plan.statements[0]
    assert statement.label == "hedged" and "secondhand" in statement.reasons
    text = render_answer(plan, template_draft(plan, "en"), "en")
    assert text.startswith("According to businessinsight.news") and "reported second-hand" in text


@pytest.mark.parametrize("credit", [
    CREDIT,
    "The International Energy Agency's report was published on Wednesday, according to the IEA. ",
    "### Published by the IEA. ",
])
def test_a_page_titled_after_and_credited_to_one_organization_counts(credit):
    assert _support(credit + FIGURE) == "secondhand"


@pytest.mark.parametrize("other", [
    "Rho Motion also tracks sales. ",
    "According to Gartner, demand is rising. ",
    "Omdia said demand is rising. ",
    "Demand is rising, Omdia said. ",
    "A separate report by Omdia looks at demand. ",
])
def test_another_named_organization_makes_the_source_unclear(other):
    assert _support(CREDIT + other + FIGURE) == "misattributed"


@pytest.mark.parametrize(("title", "text"), [
    ("Global EV sales pass 17 million", CREDIT + FIGURE),                       # not in the title
    (TITLE, "The IEA is based in Paris. " + FIGURE),                            # named, but not credited
    (TITLE, "This is according to critics of the IEA. " + FIGURE),
    (TITLE, "The minister welcomed a report by a panel that the IEA had criticised. " + FIGURE),
    ("IEA-News: EV sales", "This is according to a report by a consultancy. " + FIGURE),
])
def test_an_organization_named_only_in_passing_does_not_count(title, text):
    assert _support(text, title) == "misattributed"


@pytest.mark.parametrize("figure", [
    "Global sales exceeded 17 million in 2025. ",
    "Global sales exceeded 17 million this year. ",
    "Global sales exceeded 17 million in 2023, before a rise in 2024. ",
    "Global sales were 14 million in 2024. ",
])
def test_a_figure_for_a_different_year_or_another_figure_does_not_count(figure):
    assert _support(CREDIT + figure) == "misattributed"
