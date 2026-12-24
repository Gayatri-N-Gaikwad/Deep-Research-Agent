"""Unit tests for redirect unwrapping and listing-page detection."""

import pytest

from research_agent.evidence_models import EvidenceInput
from research_agent.nodes.evidence_store import add_evidence, normalize_url
from research_agent.organization_config import organization_owns_domain
from research_agent.url_rules import is_listing_page, unwrap_redirect

CHECKPOINT = (
    "https://protect.checkpoint.com/v2/___https:/about.bnef.com/insights/ev-outlook/?a=1___"
    ".YzJlOmFjbWU6YzpvOjEyMw"
)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (CHECKPOINT, "https://about.bnef.com/insights/ev-outlook/?a=1"),
        ("https://protect.checkpoint.com/v2/r01/___https://iea.org/a___b___.tok", "https://iea.org/a___b"),
        ("https://eur01.safelinks.protection.outlook.com/?url=https%3A%2F%2Fwww.iea.org%2Freports&data=x",
         "https://www.iea.org/reports"),
        ("https://urldefense.com/v3/__https://www.imf.org/en/data__;!!token$", "https://www.imf.org/en/data"),
        ("https://www.google.com/url?q=https://oecd.org/x&sa=D", "https://oecd.org/x"),
        ("https://l.facebook.com/l.php?u=https%3A%2F%2Facea.auto%2Fx&h=1", "https://acea.auto/x"),
    ],
)
def test_known_redirects_are_unwrapped(url, expected):
    assert unwrap_redirect(url) == expected


def test_nested_redirects_are_unwrapped():
    assert unwrap_redirect("https://www.google.com/url?q=" + CHECKPOINT.split("?")[0] + "___.t").startswith(
        "https://about.bnef.com/insights/ev-outlook"
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://protect.checkpoint.com/v2/no-target",
        "https://protect.checkpoint.com/v2/___javascript:alert(1)___.token",
        "https://www.google.com/url?q=not-a-url",
        "https://www.google.com/search?q=https://iea.org",
        "https://example.com/?url=https://iea.org/x",
        "https://notgoogle.com/url?q=https://iea.org/x",
        "",
    ],
)
def test_other_urls_are_left_unchanged(url):
    assert unwrap_redirect(url) == url


def test_store_uses_the_real_domain_and_keeps_the_original_url():
    items = [
        EvidenceInput(url=CHECKPOINT, rank=1, retrieved_at="now"),
        EvidenceInput(url="https://about.bnef.com/insights/ev-outlook?a=1", rank=2, retrieved_at="now"),
    ]
    store = add_evidence([], items)
    assert normalize_url(CHECKPOINT) == "https://about.bnef.com/insights/ev-outlook?a=1"
    assert len(store) == 1
    assert store[0].url == CHECKPOINT
    assert store[0].domain == "about.bnef.com"
    assert organization_owns_domain("BNEF", store[0].domain)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://a.com/search", True),
        ("https://a.com/en/Search/results", True),
        ("https://a.com/search.php?x=1", True),
        ("https://a.com/find?q=ev", True),
        ("https://a.com/find?query=ev", True),
        ("https://a.com/?s=ev", True),
        ("https://a.com/news/page/12/", True),
        ("https://a.com/tag/ev/", True),
        ("https://a.com/category/cars", True),
        ("https://www.google.com/url?q=https://a.com/tag/ev", True),
        ("https://www.google.com/url?q=https://a.com/report", False),
        ("https://a.com/research/ev", False),
        ("https://a.com/searching-for-lithium", False),
        ("https://a.com/page/about", False),
        ("https://a.com/articles/1?s=20", False),
        ("https://a.com/categories-of-ev", False),
        ("https://a.com/report?id=5", False),
        ("", False),
    ],
)
def test_listing_pages_are_detected_by_whole_segments(url, expected):
    assert is_listing_page(url) is expected
