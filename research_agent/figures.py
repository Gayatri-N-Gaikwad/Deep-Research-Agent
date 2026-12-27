"""Read the figures in a text and check that a claim's figures appear in its evidence.

Years are left out: they are checked separately. Digits and units may be English, Hindi or
Marathi. Fractions in words ("a quarter") are read in English only.
"""

import math
import re
from typing import NamedTuple

from research_agent.indic_text import fold
from research_agent.year_scope import _STATED_YEAR

_SCALES = {
    "thousand": 1e3, "k": 1e3, "lakh": 1e5, "million": 1e6, "mn": 1e6, "m": 1e6,
    "crore": 1e7, "billion": 1e9, "bn": 1e9, "trillion": 1e12, "tn": 1e12,
}
# Matched as stems of folded text, because Marathi attaches suffixes: "टक्के", "टक्क्यांवर".
_DEVANAGARI_SCALES = {
    "हजार": 1e3, "लाख": 1e5, "मिलियन": 1e6, "दशलक्ष": 1e6, "करोड": 1e7, "कोटी": 1e7,
    "बिलियन": 1e9, "अब्ज": 1e9, "अरब": 1e9, "ट्रिलियन": 1e12,
}
_DEVANAGARI_PERCENT = ("प्रतिशत", "फीसदी", "टक्क")
_SCALES.update(_DEVANAGARI_SCALES)
# "88,9 percent": only one or two digits, and a unit, tell it from a thousands separator or a list.
_DECIMAL_COMMA = r"\d{1,3},\d{1,2}(?=\s*(?:%|per\s?cent|million|billion|trillion))"
_NUMBER = re.compile(
    rf"(?<![A-Za-z\d.,])(\d{{1,3}}(?:,\d{{2,3}})*,\d{{3}}(?:\.\d+)?|{_DECIMAL_COMMA}|\d+(?:\.\d+)?)"
    r"(?:[\s-]*(%|(?:per\s?cent|percentage|thousand|lakh|million|mn|crore|billion|bn|trillion|tn)\b"
    rf"|{'|'.join([*_DEVANAGARI_SCALES, *_DEVANAGARI_PERCENT])})|([mk])\b)?"
    r"((?<=lakh)\s+crore\b|(?<=लाख)\s+(?:करोड|कोटी))?",  # "5 lakh crore" is 5 trillion
    re.IGNORECASE,
)
_RANGE_LINK = re.compile(r"\s*(?:[-\u2013\u2014]|to)\s*", re.IGNORECASE)
_COUNTS = {word: n for n, word in enumerate("one two three four five six seven eight nine ten".split(), start=1)}
_ONE_IN_N = re.compile(rf"\b({'|'.join(_COUNTS)}) in ({'|'.join(_COUNTS)})\b", re.IGNORECASE)
_FRACTIONS = (
    (re.compile(r"\bthree[\s-]quarters\b", re.IGNORECASE), 75.0),
    (re.compile(r"\btwo[\s-]thirds\b", re.IGNORECASE), 200 / 3),
    (re.compile(r"(?<!first )(?<!second )\bhalf of\b(?!\s+(?:19|20)\d\d)", re.IGNORECASE), 50.0),
    (re.compile(r"\b(?:a|one)[\s-]third of\b", re.IGNORECASE), 100 / 3),
    (re.compile(r"\b(?:a|one)[\s-]quarter\b(?!\s+of\s+(?:19|20)\d\d)", re.IGNORECASE), 25.0),
)
_WORD_TOLERANCE = 2.5  # percentage points: "one in five" may describe 18.9%


# TODO (when the Hindi/Marathi work starts): add Hindi and Marathi month names.
MONTHS = ("january february march april may june july august september october november december").split()
_MONTH = r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_DAY = r"(3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?"
_DATES = (  # "30 May", "5-7 February", and "May 30", but not "In May 30 million units" or "March 12,500"
    re.compile(rf"(?<![\w.,])(?:{_DAY}\s*[-\u2013]\s*)?{_DAY}\s+(?:of\s+)?{_MONTH}\b"),
    re.compile(
        rf"\b{_MONTH}\.?\s+{_DAY}(?:\s*[-\u2013]\s*{_DAY})?"
        r"(?!\w|\s*%|\.\d|,\d{3}(?!\d)|\s*[-\u2013]\s*\d"
        r"|\s+(?:per\s?cent|percentage|thousand|lakh|million|mn|crore|billion|bn|trillion|tn|units)\b)"
    ),
)
_ISO_DATE = re.compile(r"(?<!\d)(?:19|20)\d{2}-(\d{2})-(\d{2})(?!\d)")


class Figure(NamedTuple):
    value: float
    is_percent: bool
    from_words: bool
    text: str
    start: int  # position in the folded text


def _dates_in(folded: str) -> dict[tuple[int, int], str]:
    """Return the dates of a folded text as (month, day), with "May 30" as their wording."""
    found: dict[tuple[int, int], str] = {}
    for pattern in _DATES:
        for match in pattern.finditer(folded):
            groups = [group for group in match.groups() if group]
            name = next(group for group in groups if group[0].isalpha())
            month = next(n for n, full in enumerate(MONTHS, start=1) if full.startswith(name.lower()[:3]))
            found.update({(month, int(day)): f"{name} {day}" for day in groups if day != name})
    return found


def missing_dates(claim: str, evidence: str) -> list[str]:
    """Return the claim's dates, such as "May 30", that the evidence does not contain."""
    text = fold(evidence)
    available = _dates_in(text).keys() | {(int(m), int(d)) for m, d in _ISO_DATE.findall(text)}
    return [wording for day, wording in _dates_in(fold(claim)).items() if day not in available]


def figures_in(text: str) -> list[Figure]:
    """Return the figures in text, with units applied ("17 million" is 17000000). A date is no figure."""
    folded = fold(text)
    found = [
        Figure(value, True, True, match.group(0), match.start())
        for pattern, value in _FRACTIONS for match in pattern.finditer(folded)
    ]
    for match in _ONE_IN_N.finditer(folded):
        part, whole = (_COUNTS[word.lower()] for word in match.groups())
        if part < whole:
            found.append(Figure(100 * part / whole, True, True, match.group(0), match.start()))

    without_years = folded
    for pattern in (*_DATES, _STATED_YEAR):
        without_years = pattern.sub(lambda match: " " * len(match.group(0)), without_years)
    matches = list(_NUMBER.finditer(without_years))
    for index, match in enumerate(matches):
        unit = match.group(2) or match.group(3) or ""
        if not unit and index + 1 < len(matches):
            following = matches[index + 1]
            if _RANGE_LINK.fullmatch(without_years, match.end(), following.start()):
                unit = following.group(2) or following.group(3) or ""  # "20-25%"
        number = match.group(1)
        if re.fullmatch(r"\d+,\d{1,2}", number):
            number = number.replace(",", ".")
        value = float(number.replace(",", "")) * _SCALES.get(unit.lower(), 1)
        if match.group(4):
            value *= _SCALES["crore"]
        is_percent = unit == "%" or unit.lower().startswith("per") or unit in _DEVANAGARI_PERCENT
        found.append(Figure(value, is_percent, False, match.group(0).strip(), match.start()))
    return found


def same_figure(first: Figure, second: Figure) -> bool:
    """Compare exactly, except that a fraction in words is only approximate."""
    if first.is_percent != second.is_percent:
        return False
    if first.from_words or second.from_words:
        return abs(first.value - second.value) <= _WORD_TOLERANCE
    return math.isclose(first.value, second.value, rel_tol=1e-9)


def missing_figures(claim: str, evidence: str) -> list[str]:
    """Return the claim's figures and dates, as written, that the evidence does not contain."""
    available = figures_in(evidence)
    missing = [f.text for f in figures_in(claim) if not any(same_figure(f, other) for other in available)]
    return [*missing, *missing_dates(claim, evidence)]
