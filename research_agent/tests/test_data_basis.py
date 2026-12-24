"""Unit tests for publication dates and forecast/actual detection."""

import pytest

from research_agent.data_basis import is_forecast_item, publication_date
from research_agent.evidence_models import EvidenceItem


def _item(content="", title="T", url="https://a.com/x", published_date=""):
    return EvidenceItem(
        id="E1", url=url, normalized_url=url, domain="a.com", title=title, content=content,
        rank=1, retrieved_at="now", published_date=published_date,
    )


@pytest.mark.parametrize(
    ("value", "year"),
    [
        ("2024-05-12", 2024),
        ("2024-05-12T08:00:00Z", 2024),
        ("Tue, 05 Nov 2024 10:00:00 GMT", 2024),
        ("", None),
        ("sometime in 2024", None),
    ],
)
def test_publication_date_comes_only_from_the_search_result(value, year):
    published = publication_date(_item(published_date=value))
    assert (published.year if published else None) == year


def test_years_in_titles_and_urls_never_date_an_item():
    item = _item(title="Global EV Outlook 2023", url="https://a.com/2023/05/12/outlook-2023", content="Sales in 2024.")
    assert publication_date(item) is None
    assert is_forecast_item(item, 2024, "Sales were 17 million in 2024") is False


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("The share could reach 25% in 2024.", True),
        ("Growth is projected to reach 7% in 2024.", True),
        ("Sales hit 17 million in 2024 and will rise further.", False),
        ("The share was 20% in 2024.", False),
        ("Sales could reach 20 million in 2025. The 2024 share was 20%.", False),
        ("No year here, but it could rise.", False),
        ("2024 में वृद्धि दर 7% रहने का अनुमान है।", True),
        ("2024 में वृद्धि दर 6.5% रही।", False),
        ("2024 मध्ये विक्री 25% पर्यंत पोहोचण्याची शक्यता आहे.", True),
        ("२०२४ मध्ये विक्री 20% झाली.", False),
    ],
)
def test_forecast_wording(content, expected):
    assert is_forecast_item(_item(content), 2024, "claim") is expected


@pytest.mark.parametrize(
    ("published", "claim", "expected"),
    [
        ("2023-10-01", "GDP growth of 7% in 2024", True),
        ("2024-04-01", "GDP growth of 7% in 2024", True),
        ("2025-04-01", "GDP growth of 7% in 2024", False),
        ("2024-07-01", "Sales rose 25% in the first quarter of 2024", False),
        ("2024-11-20", "Nations agreed a $300bn goal in 2024", False),
        ("2024-04-01", "2024 में बिक्री 25% रही", True),
        ("2024-07-01", "2024 की पहली तिमाही में बिक्री 25% बढ़ी", False),
    ],
)
def test_known_publication_date_before_the_year_ended(published, claim, expected):
    assert is_forecast_item(_item("Text.", published_date=published), 2024, claim) is expected
