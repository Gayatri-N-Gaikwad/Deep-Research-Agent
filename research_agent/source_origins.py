"""Count independent origins, so that copies of one wire story are not taken for agreement."""

import re
from typing import Optional, Sequence

from research_agent.data_basis import split_sentences
from research_agent.evidence_models import EvidenceItem
from research_agent.figures import figures_in, same_figure
from research_agent.indic_text import fold
from research_agent.organization_config import (
    ORGANIZATION_DOMAINS,
    attributed_organizations,
    is_own_site,
    names_credited_in,
    organizations_named_in,
    text_names_organization,
)
from research_agent.source_types import host_matches_domain

# News agency -> the names it is credited by, and its own site.
_AGENCIES: dict[str, tuple[str, str]] = {
    "Reuters": (r"Reuters", "reuters.com"),
    "AP": (r"AP|(?:The )?Associated Press", "apnews.com"),
    "PTI": (r"PTI|Press Trust of India", "ptinews.com"),
    "AFP": (r"AFP|Agence France-Presse", "afp.com"),
    "ANI": (r"ANI", "aninews.in"),
    "IANS": (r"IANS", "ians.in"),
}
# A credit, not a mere mention: "(Reuters)", "Reuters - ...", "With inputs from PTI", "Source: AP".
_CREDITS = {
    agency: re.compile(
        rf"\((?:with )?(?:{names})(?: inputs)?\)|(?:^|\n)\s*(?:{names})\s*[-\u2013\u2014:|]"
        rf"|(?:[Ii]nputs? from|[Ss]ource:|[Bb]y|\u00a9|[Aa]ccording to|told)\s+(?:{names})\b"
    )
    for agency, (names, _) in _AGENCIES.items()
}
# TODO(hi/mr): own-data wording in Hindi and Marathi is not recognized yet.
_OWN_DATA = re.compile(
    r"\bour\s+(?:own\s+)?(?:count|data|database|survey|tally|tracker|estimates?|figures|analysis|calculations?)\b"
    r"|\bwe\s+(?:counted|surveyed|tracked|calculated|estimated?)\b",
    re.IGNORECASE,
)
_QUOTE_MARK = re.compile("[\"\u201c\u201d]")
_COPY_RUN_WORDS = 8  # two texts share a passage when they share runs of this many words
_COPY_MIN_RUNS = 8  # below this a text is too short to judge
_COPY_SHARE = 0.5  # of the shorter text's runs


def _agencies(item: EvidenceItem) -> set[str]:
    text = fold(f"{item.title}\n{item.content}")
    return {
        agency for agency, (_, site) in _AGENCIES.items()
        if host_matches_domain(item.domain, site) or _CREDITS[agency].search(text)
    }


def _word_runs(item: EvidenceItem) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", fold(item.content).casefold())
    return {tuple(words[n:n + _COPY_RUN_WORDS]) for n in range(len(words) - _COPY_RUN_WORDS + 1)}


def _same_origin(first: EvidenceItem, second: EvidenceItem) -> bool:
    if first.domain == second.domain or _agencies(first) & _agencies(second):
        return True
    runs, other_runs = _word_runs(first), _word_runs(second)
    shorter = min(len(runs), len(other_runs))
    return shorter >= _COPY_MIN_RUNS and len(runs & other_runs) >= _COPY_SHARE * shorter


def count_origins(items: Sequence[EvidenceItem]) -> int:
    """Return how many independent origins the items have; A=B and B=C make one origin."""
    groups: list[list[EvidenceItem]] = []
    for item in items:
        linked = [group for group in groups if any(_same_origin(item, member) for member in group)]
        groups = [group for group in groups if group not in linked]
        groups.append([item, *(member for group in linked for member in group)])
    return len(groups)


def count_figure_origins(claim: str, items: Sequence[EvidenceItem]) -> tuple[int, bool]:
    """Return how many origins a claim's figures have, and whether the origin of every page is known.

    When an organization's own figure is involved, a page is a separate origin only if it shows
    its own data or credits another known organization. Pages that repeat the figure are one
    origin with the organization, and pages of unknown origin add none.
    """
    figures = figures_in(claim)
    claimed = attributed_organizations(claim)
    owners = {item.id: _owner(item, claimed) for item in items}
    anchors = {*claimed, *filter(None, owners.values())}
    if not figures or not anchors:
        return count_origins(items), True
    origins: dict[str, str] = {}
    for item in items:
        sentences = [
            sentence for sentence in split_sentences(f"{item.title}\n{item.content}")
            if any(same_figure(figure, wanted) for figure in figures_in(sentence) for wanted in figures)
        ]
        origin = _figure_origin(item, owners[item.id], sentences, anchors)
        if origin:
            origins[item.id] = origin
    # One page for each origin; pages that are visible copies of each other still count once.
    pages = {origins[item.id]: item for item in reversed(items) if item.id in origins}
    return max(1, count_origins(list(pages.values()))), len(origins) == len(items)


def _owner(item: EvidenceItem, claimed: Sequence[str]) -> Optional[str]:
    return next((name for name in [*claimed, *ORGANIZATION_DOMAINS] if is_own_site(name, item.domain)), None)


def _figure_origin(item: EvidenceItem, owner: Optional[str], sentences: list[str], anchors: set[str]) -> Optional[str]:
    """Return whose figure the page gives: an organization, the page's own domain, or None if unclear."""
    text = "\n".join(sentences)
    page = f"{item.title}\n{item.content}"
    named = {*organizations_named_in(text), *(name for name in anchors if text_names_organization(text, name))}
    credited = names_credited_in(text)
    if owner:
        return owner if not named - {owner} else None
    if credited:
        known = [name for name in named if all(text_names_organization(credit, name) for credit in credited)]
        return known[0] if len(known) == len(named) == 1 else None
    if named - anchors:
        return None
    repeated = [name for name in anchors if text_names_organization(page, name)]
    if repeated:
        return repeated[0] if len(repeated) == 1 else None
    own_data = any(_OWN_DATA.search(sentence) and not _QUOTE_MARK.search(sentence) for sentence in sentences)
    return item.domain if own_data and not organizations_named_in(page) and not names_credited_in(page) else None
