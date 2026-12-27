"""Check that a rewording keeps the claim's direction ("rose", "above") and negation.

Words of one group are interchangeable; opposite groups are not. The check cannot see who a
direction belongs to: "A sold more than B" and "B sold more than A" look the same to it.

TODO (when the Hindi/Marathi work starts): add Hindi and Marathi words to both constants.
Until then a text in those languages passes unchecked.
"""

import re
from typing import Optional

from research_agent.indic_text import fold

_AMOUNT = r"(?=\s+(?:about\s+|around\s+|nearly\s+|almost\s+|roughly\s+|some\s+)?[$\u20ac\u00a3\u20b9]?\d)"
_NOT_A_YEAR = r"(?!\s+(?:19|20)\d{2}\b(?!,))"

# (pair, side) -> words. Tried in this order and each word counts once, so that "fell short of" is
# not read as "fell", nor "no more than" as "more" or as a negation.
DIRECTION_WORDS: tuple[tuple[str, str, str], ...] = (
    ("level", "down", r"at most|up to|(?:no|not) (?:more|higher|greater) than|(?:fall|falls|fell|falling|fallen) short"),
    ("level", "up", r"at least|(?:no|not) (?:less|fewer|lower) than"),
    ("change", "up",
     r"rise|rises|rose|risen|rising|increas(?:e|es|ed|ing)|grow|grows|grew|grown|growing|growth|climb(?:s|ed|ing)?"
     r"|gain(?:s|ed|ing)?|jump(?:s|ed|ing)?|surg(?:e|es|ed|ing)|soar(?:s|ed|ing)?|expand(?:s|ed|ing)?|expansion"
     r"|doubled|tripled|up(?=\s+(?:by|from)\b)|(?<!set )up" + _AMOUNT),
    ("change", "down",
     r"fall|falls|fell|fallen|falling|declin(?:e|es|ed|ing)|decreas(?:e|es|ed|ing)|drop(?:s|ped|ping)?"
     r"|shrink(?:s|ing)?|shrank|shrunk|plung(?:e|es|ed|ing)|slump(?:s|ed|ing)?|slid|contract(?:ed|ion)"
     r"|reduc(?:e|es|ed|ing|tions?)|halved|down(?=\s+(?:by|from)\b)|down" + _AMOUNT),
    ("level", "up",
     r"above|exceed(?:s|ed|ing)?|surpass(?:es|ed|ing)?|topped|more|higher|greater|over" + _NOT_A_YEAR + _AMOUNT),
    ("level", "down",
     r"below|miss(?:es|ed|ing)?|less|fewer|lower|under" + _NOT_A_YEAR + _AMOUNT),
)
NEGATION_WORDS = r"not|cannot|no|never|none|neither|nor|without|(?:fail|fails|failed|failing) to|\w+n't"

_DIRECTIONS = [(pair, side, re.compile(rf"\b(?:{words})\b", re.IGNORECASE)) for pair, side, words in DIRECTION_WORDS]
_NEGATION = re.compile(rf"\b(?:{NEGATION_WORDS})\b", re.IGNORECASE)
_DISAGREE = re.compile(r"\b(?:do|does|did) not (?:agree|match)\b", re.IGNORECASE)  # how a conflict may be put

_Direction = tuple[str, str]


def direction_errors(
    text: str, claim: str, opposing_passage: Optional[str] = None, may_shorten: bool = False
) -> list[str]:
    """Return the directions and negations that text adds to, or drops from, its claim.

    For a conflict, pass the opposing passage ("" if unknown): its words are allowed too, but the
    claim's own stay required. With ``may_shorten`` the claim is a longer passage, of which the text
    may leave out a "rose" or "fell", but never an "above", a "below" or a negation.
    """
    is_conflict = opposing_passage is not None
    said, said_not = _read(_DISAGREE.sub(" ", _plain(text)) if is_conflict else text)
    claimed, claimed_not = _read(claim)
    required = {key: word for key, word in claimed.items() if key[0] == "level" or not may_shorten}
    allowed, allowed_not = _read(f"{claim}\n{opposing_passage or ''}")

    errors = [f"{word!r} is not what the statement says" for word in _unmatched(said, allowed)]
    errors += [f"leaves out or reverses {word!r}" for word in _unmatched(required, said)]
    if said_not and not allowed_not:
        errors.append(f"{said_not!r} is not in the statement")
    if claimed_not and not said_not:
        errors.append(f"leaves out {claimed_not!r}")
    return errors


def _plain(text: str) -> str:
    return fold(text).replace("\u2019", "'")


def _read(text: str) -> tuple[dict[_Direction, str], str]:
    """Return the first word found for each direction, and the first negation or ""."""
    rest, found = _plain(text), {}
    for pair, side, pattern in _DIRECTIONS:
        match = pattern.search(rest)
        if match:
            found.setdefault((pair, side), match.group(0))
            rest = pattern.sub(" ", rest)
    negation = _NEGATION.search(rest)
    return found, negation.group(0) if negation else ""


def _unmatched(directions: dict[_Direction, str], other: dict[_Direction, str]) -> list[str]:
    """Return the words whose direction the other text lacks.

    "25% higher" matches "rose 25%": the other pair will do when this one is absent there.
    """
    other_pairs, other_sides = {pair for pair, _ in other}, {side for _, side in other}
    return [
        word for (pair, side), word in directions.items()
        if (pair, side) not in other and (pair in other_pairs or side not in other_sides)
    ]
