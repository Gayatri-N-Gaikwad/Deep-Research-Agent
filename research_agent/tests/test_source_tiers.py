"""Offline tests for the source tiers the statement policy uses."""

import pytest

from research_agent.source_tiers import source_tier


@pytest.mark.parametrize(
    ("url", "tier"),
    [
        ("https://www.census.gov/data", "authoritative"),
        ("https://mospi.gov.in/x", "authoritative"),
        ("https://www.iea.org/reports/x", "authoritative"),
        ("https://mfe-prod.idc.com/x", "authoritative"),
        ("https://ec.europa.eu/eurostat", "authoritative"),
        ("https://www.reuters.com/a", "reputable"),
        ("https://freereports.online/a", "low"),
        ("https://www.linkedin.com/posts/a", "low"),
        ("https://www.reuters.com/tag/ev", "low"),  # a listing page changes over time
        ("https://midapower.com/news/a", "unrated"),
        ("https://notreuters.com/a", "unrated"),
        ("https://reuters.com.evil.example/a", "unrated"),
        ("https://m.thehindu.com/business/a", "reputable"),
        ("https://thehindu.com.example.org/a", "unrated"),
        ("https://example.org/reuters.com/a", "unrated"),
        ("https://myfreereports.online/a", "unrated"),
        ("https://sub.freereports.online/a", "low"),
        ("https://www.iea-analytics.org/a", "unrated"),
        ("", "unrated"),
    ],
)
def test_source_tier(url, tier):
    assert source_tier(url) == tier


@pytest.mark.parametrize(
    "url",
    [
        "https://www.theguardian.com/commentisfree/2026/dec/01/a",
        "https://www.theguardian.com/us-news/commentisfree/2026/dec/01/a",
        "https://www.thehindu.com/opinion/op-ed/a",
        "https://indianexpress.com/article/opinion/columns/a",
        "https://indianexpress.com/article/technology/sponsored/a",
        "https://brandstories.livemint.com/a",
        "https://www.heise.de/meinung/a",
        "https://apnews.com/press-release/pr-newswire/a",
        "https://www.business-standard.com/content/press-releases-ani/a",
    ],
)
def test_opinion_sponsored_and_press_release_pages_are_not_reputable(url):
    assert source_tier(url) == "unrated"


@pytest.mark.parametrize(
    ("title", "content"),
    [
        ("Opinion | Why EVs will win", ""),
        ("Why EVs will win - Opinion", ""),
        ("Sponsored: The EV future", ""),
        ("EV maker grows", "NEW YORK, Jan. 5, 2025 /PRNewswire/ -- The company said"),
        ("EV maker grows", "LONDON--(BUSINESS WIRE)--The company said"),
        ("EV maker grows", "This is sponsored content from our partner."),
    ],
)
def test_page_text_can_also_show_that_a_page_is_not_reporting(title, content):
    assert source_tier("https://www.reuters.com/a", title, content) == "unrated"
    assert source_tier("https://www.idc.com/a", title, content) == "authoritative"  # its own release


@pytest.mark.parametrize(
    ("url", "title", "content"),
    [
        ("https://www.livemint.com/news/paid-leave-and-brand-deals", "Paid leave and brand deals", ""),
        ("https://www.reuters.com/a", "Public opinion on EVs shifts", "The firm said in a press release that sales rose."),
        ("https://www.reuters.com/a", "Sponsored teams race EVs", ""),
    ],
)
def test_ordinary_reporting_stays_reputable(url, title, content):
    assert source_tier(url, title, content) == "reputable"
