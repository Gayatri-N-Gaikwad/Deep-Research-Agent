"""Offline tests: which pages of a shallow search may be used."""

from research_agent.nodes.source_quality import source_quality
from research_agent.state import create_initial_state
from research_agent.tests.test_stage7_signoff import _item


def _kept(*pages):
    """Each page is (URL, content); returns the domains that are kept, in order."""
    store = [
        _item(n, url.split("/")[0], content).model_copy(update={"url": f"https://{url}", "rank": n})
        for n, (url, content) in enumerate(pages, start=1)
    ]
    return [item.domain for item in source_quality({**create_initial_state("Q"), "evidence_store": store})["evidence_store"]]


def test_junk_is_removed():
    assert _kept(
        ("reddit.com/r/a", "text"), ("a.com/tag/ev", "text"), ("b.com/1", "  \n"), ("freereports.online/1", "text"), ("c.com/1", "text"),
    ) == ["c.com"]


def test_better_sources_come_first_and_then_the_search_order():
    assert _kept(("b.com/1", "t"), ("a.com/1", "t"), ("reuters.com/1", "t"), ("iea.org/1", "t"), ("bbc.com/1", "t")) == [
        "iea.org", "reuters.com", "bbc.com", "b.com"  # at most four
    ]


def test_low_tier_pages_are_used_only_when_there_is_nothing_else():
    assert _kept(("reddit.com/r/a", "text"), ("youtube.com/watch", "text"), ("a.com/tag/ev", "text"), ("b.com/1", "")) == [
        "reddit.com", "youtube.com"  # the listing page and the empty page stay out
    ]


def test_nothing_usable_leaves_an_empty_store():
    assert _kept(("a.com/tag/ev", "text"), ("b.com/1", "")) == []


def test_ids_and_the_raw_results_are_unchanged():
    state = {**create_initial_state("Q"), "evidence": [{"source_url": "x"}], "evidence_store": [
        _item(1, "reddit.com", "t"), _item(2, "iea.org", "t")]}
    out = source_quality(state)
    assert [item.id for item in out["evidence_store"]] == ["E2"] and out["evidence"] == state["evidence"]
    assert len(state["evidence_store"]) == 2
