"""Offline tests: an organization's name inside a non-official site's own name is not that organization."""

import pytest

from research_agent.nodes.cross_verification import (
    _covering_ids,
    _organization_support,
    _set_source_kinds,
    select_first_pass,
)
from research_agent.organization_config import organizations_named_in, without_site_name
from research_agent.statement_policy import build_statement_plan
from research_agent.tests.test_stage7_signoff import _item
from research_agent.tests.test_statement_policy import _c, _state

CLAIM = "The IEA reports sales of 17.1 million in 2024"
SITE = "iea-analytics.org"


def _support(claim, text, domain=SITE, title="EV sales"):
    return _organization_support(_c(claim), {"E1": _item(1, domain, text, title)}, {})


@pytest.mark.parametrize(
    "text",
    [
        "IEA-Analytics says sales reached 17.1 million in 2024.",
        "IEA Analytics says sales reached 17.1 million in 2024.",
        "IEA-analytics.org says sales reached 17.1 million in 2024.",
        "IEA\u2011Analytics says sales reached 17.1 million in 2024.",  # the typographic hyphen Groq writes
    ],
)
def test_a_sites_own_name_is_not_a_report_by_the_organization(text):
    assert _support(CLAIM, text) == {"IEA": "misattributed"}


@pytest.mark.parametrize(
    "text",
    [
        "According to the IEA, sales reached 17.1 million in 2024.",
        "IEA-Analytics: the IEA says sales reached 17.1 million in 2024.",
        "The International Energy Agency counted 17.1 million in 2024.",
        "IEA analytics show sales of 17.1 million in 2024.",  # an ordinary word after the real name
    ],
)
def test_a_real_citation_on_such_a_site_still_counts(text):
    assert _support(CLAIM, text) == {"IEA": "secondhand"}


def test_site_name_is_ignored_on_other_labels_and_spellings():
    assert _support(CLAIM, "IEA Analytics says 17.1 million in 2024.", "www.ieaanalytics.com") == {"IEA": "misattributed"}
    assert _support("Gartner reported 17.1 million in 2024", "Gartner-Data says 17.1 million in 2024.", "gartner-data.com") == {
        "Gartner": "misattributed"
    }
    assert _support("Gartner reported 17.1 million in 2024", "Gartner says 17.1 million in 2024.", "gartner-data.com") == {
        "Gartner": "secondhand"
    }


@pytest.mark.parametrize("domain", ["iea.org", "iea.blob.core.windows.net", "iea.example.com", "reuters.com"])
def test_other_sites_are_read_as_before(domain):
    """Official sites, a label that is exactly the name, and sites without the name lose nothing."""
    assert organizations_named_in(without_site_name("IEA Analytics and the IEA", domain)) == ["IEA"]
    assert without_site_name("IEA-Analytics report", domain) == "IEA-Analytics report"


def test_claim_about_the_site_itself_is_not_a_claim_about_the_organization():
    claim = _c("IEA-Analytics reports sales of 17.1 million in 2024")
    items = {"E1": _item(1, SITE, "IEA-Analytics says sales reached 17.1 million in 2024.")}
    assert _organization_support(claim, items, {}) == {}
    assert _set_source_kinds([claim], items)[0].source_kind == "none"
    statement = build_statement_plan(_state([claim], store=list(items.values()))).statements[0]
    assert (statement.label, statement.reasons, statement.sources) == ("hedged", ["weak_sources"], [SITE])


def test_explanation_is_not_covered_by_the_sites_name():
    claim = _c("The IEA counts hybrids", ids=("E1", "E2"))
    items = {"E1": _item(1, SITE, "IEA-Analytics counts hybrids."), "E2": _item(2, "a.com", "The IEA counts hybrids.")}
    assert _covering_ids(claim, items, {}) == ["E2"]


def test_site_is_not_pinned_for_the_organization():
    store = [
        _item(1, SITE, "IEA-Analytics says sales rose."),
        _item(2, "a.com", "The IEA says sales rose."),
    ]
    _, pinned = select_first_pass(store, ["Sales"], "What does the IEA say about sales?")
    assert pinned == ["E2"]


def test_false_attribution_is_withheld_and_a_real_one_is_hedged():
    def label(text):
        item = _item(1, SITE, text)
        claim = _c(CLAIM, organization_support=_organization_support(_c(CLAIM), {"E1": item}, {}))
        return build_statement_plan(_state([claim], store=[item])).statements[0].label

    assert label("IEA-Analytics says sales reached 17.1 million in 2024.") == "withheld"
    assert label("According to the IEA, sales reached 17.1 million in 2024.") == "hedged"
