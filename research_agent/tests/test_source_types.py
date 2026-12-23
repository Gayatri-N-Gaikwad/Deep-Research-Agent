"""Offline tests for the shared source type classifier."""

import pytest

from research_agent.source_types import classify_source


@pytest.mark.parametrize(
    "domain",
    [
        "instagram.com", "www.instagram.com", "medium.com", "blog.medium.com",
        "youtube.com", "m.youtube.com", "facebook.com", "l.facebook.com",
        "linkedin.com", "www.linkedin.com", "quora.com", "www.quora.com",
        "reddit.com", "old.reddit.com", "x.com", "www.x.com",
        "tiktok.com", "www.tiktok.com",
    ],
)
def test_user_generated_sites_include_subdomains(domain):
    assert classify_source(domain) == "user_generated"


@pytest.mark.parametrize(
    "domain",
    ["agency.gov", "example.edu", "example.int", "university.ac.in", "agency.gov.uk"],
)
def test_government_and_academic_domains(domain):
    assert classify_source(domain) == "government_academic"


def test_other_domain_is_other():
    assert classify_source("example.org") == "other"
