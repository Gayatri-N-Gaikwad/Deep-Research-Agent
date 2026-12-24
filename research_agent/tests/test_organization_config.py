"""Unit tests for organization names and explicit domains used by evidence pins."""

import pytest

from research_agent.evidence_models import Claim, EvidenceItem
from research_agent.organization_config import (
    organization_owns_domain,
    organizations_named_in,
)


@pytest.mark.parametrize(
    ("organization", "domain", "expected"),
    [
        ("IEA", "iea.org", True),
        ("IEA", "www.iea.org", True),
        ("IEA", "data.IEA.org", True),
        ("IEA", "notiea.org", False),
        ("IEA", "iea.org.example.com", False),
        ("IEA", "iea.blob.core.windows.net", True),
        ("IEA", "sub.iea.blob.core.windows.net", False),
        ("IEA", "other.blob.core.windows.net", False),
        ("IEA", "windows.net", False),
        ("IEA", "bnef.com", False),
        ("BNEF", "about.bnef.com", True),
        ("IMF", "imf.org", True),
        ("OECD", "oecd.org", True),
        ("RBI", "rbi.org.in", True),
        ("MoSPI", "mospi.gov.in", True),
        ("NPCI", "npci.org.in", True),
        ("Rho Motion", "rhomotion.com", True),
        ("EV-Volumes", "ev-volumes.com", True),
        ("Ember", "ember-energy.org", True),
        ("Ember", "december-energy.org", False),
        ("ICCT", "theicct.org", True),
        ("EAFO", "alternative-fuels-observatory.ec.europa.eu", True),
        ("EAFO", "ec.europa.eu", False),
        ("MarkLines", "marklines.com", True),
        ("ACEA", "acea.auto", True),
        ("JATO", "www.jato.com", True),
        ("JATO", "notjato.com", False),
        ("IDC", "my.idc.com", True),
        ("Counterpoint Research", "counterpointresearch.com", True),
        ("Cox Automotive", "www.coxautoinc.com", True),
        ("World Bank", "data.worldbank.org", True),
        ("IEA", "", False),
    ],
)
def test_organization_owns_only_its_explicit_domains(organization, domain, expected):
    assert organization_owns_domain(organization, domain) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("What does the International Energy Agency project?", ["IEA"]),
        ("IEA's outlook versus BloombergNEF", ["IEA", "BNEF"]),
        ("iea and bloomberg nef figures", ["BNEF"]),
        ("Rho Motion and EV Volumes trackers", ["Rho Motion", "EV-Volumes"]),
        ("Ember data", ["Ember"]),
        ("IDC versus Counterpoint's data", ["IDC", "Counterpoint Research"]),
        ("a counterpoint to that view", []),
        ("Cox Automotive and the World Bank", ["Cox Automotive", "World Bank"]),
        ("JATO Dynamics and jato dynamics", ["JATO"]),
        ("the international energy agency", ["IEA"]),
        ("ev volumes, rho motion and EVVolumes", ["Rho Motion", "EV-Volumes"]),
        ("rbi imf oecd jato", []),
        ("The market grew as turbine output rose", []),
        ("International Council on Clean Transportation", ["ICCT"]),
        ("European Alternative Fuels Observatory", ["EAFO"]),
        ("Marklines and the European Automobile Manufacturers\u2019 Association", ["MarkLines", "ACEA"]),
        ("A panacea for sales in December, members said", []),
        ("", []),
    ],
)
def test_organizations_are_named_by_whole_words_only(text, expected):
    assert organizations_named_in(text) == expected


@pytest.mark.parametrize(
    ("text", "domain"),
    [
        ("The market grew", "theguardian.com"),
        ("market growth", "theguardian.com"),
        ("Turbine output rose", "rbi.org.in"),
        ("Sales in December rose", "ember-energy.org"),
    ],
)
def test_words_containing_an_alias_never_attribute_a_primary_source(text, domain):
    """The verifier uses the same whole-word table as the pins, never letter containment."""
    from research_agent.nodes.cross_verification import _set_source_kinds

    claim = Claim(
        claim=text, sub_query="sq", supporting_ids=["E1"], status="single_source",
        note="", primary_item_id="E1",
    )
    item = EvidenceItem(
        id="E1", url=f"https://{domain}/a", normalized_url=f"https://{domain}/a", domain=domain,
        title="T", content="C", rank=1, retrieved_at="now",
    )
    checked = _set_source_kinds([claim], {"E1": item})[0]
    assert (checked.primary_item_id, checked.source_kind) == (None, "none")
