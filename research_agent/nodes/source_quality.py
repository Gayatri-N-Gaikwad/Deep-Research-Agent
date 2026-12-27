"""Shallow route: keep the best few pages of the one search, in code and without an API call."""

import logging

from research_agent.source_tiers import source_tier
from research_agent.state import ResearchState
from research_agent.synthesis_config import SHALLOW_MAX_PAGES
from research_agent.url_rules import is_listing_page

logger = logging.getLogger(__name__)

_TIER_ORDER = ("authoritative", "reputable", "unrated", "low")


def source_quality(state: ResearchState) -> ResearchState:
    """Drop listing pages, empty pages and low-tier sites, and order the rest by tier, then search rank.

    Low-tier pages are used only when nothing else is left. The raw search results stay in
    ``evidence``, and every kept page keeps its evidence ID.
    """
    store = state.get("evidence_store") or []
    tiers = {item.id: source_tier(item.url, item.title, item.content) for item in store}
    usable = [item for item in store if item.content.strip() and not is_listing_page(item.url)]
    better = [item for item in usable if tiers[item.id] != "low"]
    ordered = sorted(better or usable, key=lambda item: (_TIER_ORDER.index(tiers[item.id]), item.rank))
    kept = ordered[:SHALLOW_MAX_PAGES]
    kept_ids = [item.id for item in kept]
    logger.info(
        "source_quality kept=%s dropped=%s only_low_tier=%s",
        [f"{eid} ({tiers[eid]})" for eid in kept_ids],
        [f"{item.id} {item.domain} ({tiers[item.id]})" for item in store if item.id not in kept_ids],
        bool(kept) and not better,
    )
    return {**state, "evidence_store": kept}
