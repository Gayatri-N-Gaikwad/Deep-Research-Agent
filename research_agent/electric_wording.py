"""Keep apart battery-electric vehicles and counts that include plug-in hybrids.

TODO (when the Hindi/Marathi work starts): add Hindi and Marathi words.
"""

import re
from typing import Literal, Optional, Sequence

from research_agent.indic_text import fold

ElectricKind = Literal["battery", "plug_in", "unclear"]

_BATTERY = re.compile(
    r"\b(fully|purely|pure|all)[\s-]electric\b|\bbattery[\s-]electric\b|\bBEVs?\b|\bbattery[\s-](?:only|powered)\b"
    r"|\bpowered by batter(?:y|ies)\b", re.IGNORECASE,
)
_PLUG_IN_WORDS = r"(?:plug[\s-]?ins?|PHEVs?)\b"
_PLUG_IN = re.compile(rf"\b{_PLUG_IN_WORDS}", re.IGNORECASE)
_WITHOUT_PLUG_IN = re.compile(rf"\b(?:exclud\w*|without|not)\s+(?:\w+\s+){{0,2}}{_PLUG_IN_WORDS}", re.IGNORECASE)
_BOTH = re.compile(
    rf"\b(?:battery[\s-]electric|BEVs?)(?:\s+(?:cars?|vehicles?))?\s*(?:and|plus|\+|&)\s*{_PLUG_IN_WORDS}", re.IGNORECASE
)
_ELECTRIC = re.compile(r"\belectric\b|\bEVs?\b", re.IGNORECASE)
# "EV Volumes" and "Global EV Outlook" are names, not descriptions.
_GENERIC = re.compile(r"(?<!hybrid )\b(?:[Ee]lectric|EV(?P<plural>s?))\b(?![\s-]+[A-Z])")


def electric_kind(text: str) -> Optional[ElectricKind]:
    """Return which electric vehicles a text counts, or None when it is not about them."""
    plain = fold(text)
    if _BOTH.search(plain):
        return "plug_in"
    rest, excluded = _WITHOUT_PLUG_IN.subn(" ", plain)
    battery, plug_in = bool(_BATTERY.search(rest)) or excluded > 0, bool(_PLUG_IN.search(rest))
    if battery != plug_in:
        return "battery" if battery else "plug_in"
    return "unclear" if battery or _ELECTRIC.search(plain) else None


def kind_in_sources(claim: str, sentences: Sequence[str]) -> Optional[ElectricKind]:
    """Return the kind the sources give for the claim's figure; one that says it outright is enough."""
    if electric_kind(claim) is None:
        return None
    kinds = {electric_kind(sentence) for sentence in sentences} & {"battery", "plug_in"}
    return kinds.pop() if len(kinds) == 1 else "unclear"  # type: ignore[return-value]


def with_source_wording(claim: str, sentences: Sequence[str]) -> str:
    """Replace a bare "electric" or "EV" in a claim by the battery-electric wording of its sources."""
    if electric_kind(claim) != "unclear" or _BATTERY.search(fold(claim)):
        return claim
    generic = _GENERIC.search(claim)
    source = next(filter(None, map(_BATTERY.search, map(fold, sentences))), None)
    if not generic or not source:
        return claim
    prefix = (source.group(1) or "battery").lower()
    term = f"{prefix} electric" if prefix in ("fully", "purely") else f"{'all' if prefix == 'all' else 'battery'}-electric"
    if generic.group("plural") is not None:
        term += f" vehicle{generic.group('plural')}"
    if generic.start() == 0:
        term = term[0].upper() + term[1:]
    return claim[:generic.start()] + term + claim[generic.end():]
