"""Tell forecasts from actual figures, using publication dates and the source's own wording.

A publication date comes only from the search result. A year in a title or URL is never
read as one: "Global EV Outlook 2024" may cover, or be published in, a different year.
"""

from datetime import date, datetime
from email.utils import parsedate_to_datetime
import re
from typing import Optional

from research_agent.evidence_models import Claim, EvidenceItem
from research_agent.indic_text import fold
from research_agent.year_scope import data_years, stated_years

_SENTENCE_END = re.compile(r"(?<=[.!?\u0964])(?<!\.[A-Z]\.)\s+|\n+")  # does not split after "U.S."
_FORECAST_WORDING = re.compile(fold(
    r"\b(?:(?:is|are|was|were)\s+)?(?:expected|projected|forecast(?:ed)?|predicted|anticipated|set|likely|on track|poised|slated)\s+to\b"
    r"|\b(?:will|could|might|would)\b"
    r"|\b(?:projects|forecasts|predicts|expects)\s+(?:that|a|an|the|it|sales|growth|demand|gdp)\b"
    r"|ने\s+(?:का\s+अनुमान|की\s+(?:उम्मीद|संभावना))|सकत[ीाे]\s+है|पूर्वानुमान"
    r"|ण्याच[ाी]\s+(?:अंदाज|शक्यता)|अपेक्षित"
), re.IGNORECASE)
_ACTUAL_WORDING = re.compile(fold(
    r"\b(?:was|were|had|reached|hit|exceeded|accounted|sold|rose|grew|fell|stood|surpassed|topped|recorded|totall?ed)\b"
    r"|रह[ीाे]|थ[ीाे]|हु[ईआए]|पहुंच[ीाे]|बढ[ीाे]|घट[ीाे]|झाल[ीाे]|होत[ीाे]|पोहोचल[ीाे]|वाढल[ीाे]|घटल[ीाे]"
), re.IGNORECASE)
# Metrics whose value for a year is only known once the year has ended.
ANNUAL_METRIC = re.compile(fold(
    r"\b(?:share|sales|shipments?|deliveries|growth|registrations|production|output|demand|consumption|revenue|gdp|inflation|exports|imports|emissions)\b"
    r"|बिक्री|हिस्सेदारी|वृद्धि|विकास दर|उत्पादन|मांग|महंगाई|निर्यात|आयात|विक्री|वाटा|वाढ|मागणी|महागाई"
), re.IGNORECASE)
_PART_OF_YEAR = re.compile(fold(
    r"\b(?:q[1-4]|h[12]|quarter(?:ly)?|half|month(?:ly)?|so far|year[\s-]to[\s-]date|ytd|week(?:ly)?"
    r"|january|february|march|april|may\s+20\d{2}|june|july|august|september|october|november|december"
    r"|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\b"
    r"|तिमाही|छमाही|सहामाही|महीने|महिन|जनवरी|फरवरी|मार्च|अप्रैल|जून|जुलाई|अगस्त|सितंबर|अक्टूबर|नवंबर|दिसंबर"
    r"|जानेवारी|फेब्रुवारी|एप्रिल|जुलै|ऑगस्ट|सप्टेंबर|ऑक्टोबर|नोव्हेंबर|डिसेंबर"
), re.IGNORECASE)
_FRACTION_WORDS = re.compile(r"\b(?:a|one|three)[\s-]+quarters?\b|(?<!first )(?<!second )\bhalf\s+of\b(?!\s+\d)", re.IGNORECASE)
_NUMBER = re.compile(r"\d")
_FIGURE = re.compile(r"\d|\b(?:one|two|three|four) in (?:two|three|four|five|six|seven|eight|nine|ten)\b", re.IGNORECASE)


def split_sentences(text: str) -> list[str]:
    return _SENTENCE_END.split(fold(text))


def claim_years(claim: Claim) -> set[int]:
    """Return the years the claim's data covers, or the question's year if it states none."""
    return data_years(claim.claim) or ({claim.question_year} if claim.question_year else set())


def closes_forecast_gap(claim: Claim) -> bool:
    """Return True when a claim that is not a past forecast can stand as the year's figure.

    A misattributed claim cannot: nothing shows that the organization it names said so. With only the question's year to go on, it must be labelled actual and state a figure.
    """
    if "misattributed" in claim.organization_support.values():
        return False
    return claim.question_year is None or (
        claim.data_basis == "actual" and _FIGURE.search(claim.claim) is not None
    )


def with_question_year(claim: Claim, raw_query: str) -> Claim:
    """Borrow the question's year only if it names exactly one and the claim names none."""
    years = data_years(raw_query)
    borrowed = next(iter(years)) if len(years) == 1 and not stated_years(claim.claim) else None
    return claim.model_copy(update={"question_year": borrowed})


def current_year() -> int:
    return date.today().year


def publication_date(item: EvidenceItem) -> Optional[date]:
    """Return the date the search result gave for the page, or None when it gave none."""
    value = item.published_date.strip()
    if not value:
        return None
    for parse in (lambda text: datetime.fromisoformat(text.replace("Z", "+00:00")), parsedate_to_datetime):
        try:
            return parse(value).date()
        except (TypeError, ValueError):
            continue
    return None


def covers_part_of_year(text: str) -> bool:
    """Return True when text names a quarter, half or month; "a quarter of sales" is a share."""
    return _PART_OF_YEAR.search(_FRACTION_WORDS.sub(" ", fold(text))) is not None


def figure_year(raw_query: str) -> Optional[int]:
    """Return the year when the question asks for one full year's figures, else None."""
    years = data_years(raw_query)
    if len(years) != 1 or not ANNUAL_METRIC.search(fold(raw_query)) or covers_part_of_year(raw_query):
        return None
    return next(iter(years))


def gives_full_year_figure(claim: Claim, year: int) -> bool:
    """Return True when the claim states a figure for the whole of ``year``."""
    without_years = re.sub(r"\b(?:19|20)\d{2}\b", " ", claim.claim)
    return (
        year in claim_years(claim)
        and claim.answer_type != "explanation"
        and _FIGURE.search(without_years) is not None
        and not covers_part_of_year(claim.claim)
    )


def is_full_year_figure(claim_text: str) -> bool:
    """Return True for a yearly metric with a number, such as "GDP growth of 7% in 2024"."""
    text = fold(claim_text)
    if not ANNUAL_METRIC.search(text) or covers_part_of_year(text):
        return False
    return _NUMBER.search(re.sub(r"\b(?:19|20)\d{2}\b", " ", text)) is not None


def is_forecast_item(item: EvidenceItem, year: int, claim_text: str) -> bool:
    """Return True when the item can only be forecasting the claim's figure for ``year``.

    Either it was published too early to know, or every sentence naming the year is
    worded as a forecast. Anything less certain returns False.
    """
    published = publication_date(item)
    if published and (published.year < year or (published.year == year and is_full_year_figure(claim_text))):
        return True
    sentences = [s for s in split_sentences(item.content) if year in stated_years(s)]
    return bool(sentences) and all(map(_is_forecast_sentence, sentences))


def _is_forecast_sentence(sentence: str) -> bool:
    rest, cues = _FORECAST_WORDING.subn(" ", sentence)
    return cues > 0 and _ACTUAL_WORDING.search(rest) is None


def states_actual(sentence: str) -> bool:
    """Return True for past wording with no forecast wording at all."""
    return _FORECAST_WORDING.search(sentence) is None and _ACTUAL_WORDING.search(sentence) is not None


def is_past_forecast(claim: Claim) -> bool:
    """Return True for a forecast about years that have already ended."""
    years = claim_years(claim)
    return claim.data_basis == "forecast" and bool(years) and max(years) < current_year()
