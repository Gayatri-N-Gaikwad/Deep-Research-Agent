"""Unit tests for target-year derivation and stated years."""

import pytest

from research_agent.year_scope import data_years, stated_years, target_years


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Sales in 2023", {2023}),
        ("GDP in FY2024-25", {2024, 2025}),
        ("From 2020 to 2025", {2020, 2025}),
        ("Sold 2000 units", set()),
        ("Cost $2050 or 2030%", set()),
        ("Capacity of 2000 GW in 2024", {2024}),
        ("ID 120234", set()),
        ("", set()),
    ],
)
def test_stated_years(text, expected):
    assert stated_years(text) == expected


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        (["EV sales in 2023", "Time range: 2024"], {2023, 2024}),
        (["EV sales 2020-2023"], {2020, 2021, 2022, 2023}),
        (["between 2021 and 2023"], {2021, 2022, 2023}),
        (["from 2021 to 2023"], {2021, 2022, 2023}),
        (["compare 2021 and 2024"], {2021, 2024}),
        (["sales as of 2024"], {2024}),
        (["EV sales in 2024 by country"], {2024}),
        (["EV sales"], set()),
        # Open-ended wording anywhere turns the filter off.
        (["EV sales since 2020"], set()),
        (["targets by 2030", "sales in 2024"], set()),
        (["2020 onwards"], set()),
        (["post-2020 policy"], set()),
        (["growth over the last five years", "sales in 2024"], set()),
    ],
)
def test_target_years(texts, expected):
    assert target_years(texts) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Sales rose from 2019 to 2021", {2019, 2020, 2021}),
        # A deadline or a start point is not the year of the data.
        ("Must mobilize $300 billion by 2030", set()),
        ("Sales in 2019, up since 2015", {2019}),
        ("No year", set()),
    ],
)
def test_data_years_ignore_open_ended_years(text, expected):
    assert data_years(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("२०२४ में बिक्री", {2024}),
        ("2020 से 2022 तक", {2020, 2021, 2022}),
        ("2020 ते 2022", {2020, 2021, 2022}),
        ("2020 से बिक्री", set()),
        ("2030 तक", set()),
        ("2020 पासून विक्री", set()),
        ("2030 पर्यंत", set()),
        ("2024 मध्ये विक्री", {2024}),
    ],
)
def test_hindi_and_marathi_years(text, expected):
    assert target_years([text]) == expected
