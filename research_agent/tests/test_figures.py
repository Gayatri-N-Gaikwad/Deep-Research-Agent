"""Offline tests for reading and comparing the figures in claims and evidence."""

import pytest

from research_agent.figures import missing_figures


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("Sales reached 17 million in 2024", "17,000,000 cars were sold"),
        ("Sales reached 1.24 billion", "1,240 million units"),
        ("Sales reached 1,000 units", "1 thousand units"),
        ("Sales reached 5bn", "a total of $5 billion"),
        ("The share was 25%", "about 25 per cent of sales"),
        ("The share was 25%", "around a quarter of all sales"),
        ("About one in five cars was electric", "a 20% share"),
        ("About one in five cars was electric", "an 18.9% share"),
        ("The share was 20%", "a share of 20\u201325%"),
        ("Growth was 2\u202f% in Q3", "grew 2% in Q3"),
        ("GDP grew 6.5% in FY 2024-25", "GDP grew 6.5%"),
        ("Exports were 16.81 lakh", "1.681 million vehicles"),
        ("Sales rose in 2024", "no number here"),
    ],
)
def test_figure_is_found(claim, evidence):
    assert missing_figures(claim, evidence) == []


@pytest.mark.parametrize(
    ("claim", "evidence", "missing"),
    [
        ("Sales reached 99.9 million", "17 million were sold", ["99.9 million"]),
        ("Sales reached 17 billion", "17 million were sold", ["17 billion"]),
        ("The share was 25%", "25 countries took part", ["25%"]),
        ("Sales reached 17 million, up 30%", "17 million, up 25%", ["30%"]),
        ("The share was 24%", "around a quarter of 2024", ["24%"]),
        ("Half of all cars were electric", "a 20% share", ["Half of"]),
        ("The share was 25.4%", "a 25% share", ["25.4%"]),
    ],
)
def test_figure_is_missing(claim, evidence, missing):
    assert missing_figures(claim, evidence) == missing
