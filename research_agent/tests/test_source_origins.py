"""Offline tests for counting copies of one wire story as one origin."""

import pytest

from research_agent.source_origins import count_origins
from research_agent.tests.test_stage7_signoff import _item

STORY = ("Global electric car sales reached 17 million in 2024 as buyers in China took more than half of all "
         "vehicles, the agency said on Tuesday, adding that growth in Europe had stalled after subsidies ended.")


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (_item(1, "reuters.com", "Sales reached 17 million."), _item(2, "bbc.com", "LONDON (Reuters) - 17 million were sold.")),
        (_item(1, "thehindu.com", "New Delhi, Jan 5 (PTI) Sales rose."), _item(2, "livemint.com", "Sales rose. (With inputs from PTI)")),
        (_item(1, "apnews.com", "Sales rose."), _item(2, "a.com", "By The Associated Press. Sales went up.")),
        (_item(1, "a.com", STORY), _item(2, "b.com", "Markets. " + STORY)),  # an uncredited copy
        (_item(1, "iea.org", "x"), _item(2, "iea.org", "y")),
    ],
)
def test_copies_are_one_origin(first, second):
    assert count_origins([first, second]) == 1


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (_item(1, "reuters.com", "Sales rose."), _item(2, "apnews.com", "Sales rose.")),
        (_item(1, "bbc.com", "(Reuters) Sales rose."), _item(2, "ft.com", "(AP) Sales rose.")),
        (_item(1, "a.com", "17 million electric cars were sold in 2024."), _item(2, "b.com", "17 million electric cars were sold in 2024.")),
        (_item(1, "a.com", "It competes with Reuters and maps the area."), _item(2, "reuters.com", "Sales rose.")),
    ],
)
def test_independent_reports_stay_separate(first, second):
    """A short shared sentence proves nothing, and naming an agency is not crediting it."""
    assert count_origins([first, second]) == 2


def test_a_chain_of_copies_is_one_origin():
    middle = _item(2, "b.com", STORY + " (Reuters)")
    assert count_origins([_item(1, "a.com", STORY), _item(3, "reuters.com", "x"), middle]) == 1
