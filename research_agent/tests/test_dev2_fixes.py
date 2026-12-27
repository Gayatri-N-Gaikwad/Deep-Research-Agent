"""Offline tests for the second dev run: repeated forecasts, over-claiming gap lines, and dates."""

from pathlib import Path

import pytest

from research_agent.answer_template import WORDING
from research_agent.evidence_models import EvidenceItem
from research_agent.figures import figures_in, missing_dates, missing_figures
from research_agent.organization_config import attributed_organizations
from research_agent.shallow_synthesis import ShallowSentence, _checked
from research_agent.statement_policy import _repeats_actual, build_statement_plan
from research_agent.tests.test_dev1_fixes import CARS, PC, _answer, _claim, _item, _run

# --- 1. A figure shown as an actual is not repeated as a forecast ---

IDC_PAGE = _item("E1", "smtmachine-spareparts.com", "IDC pointed out that for the full year 2024, PC shipments were 262.7 million units, an increase of 1%.")
IDC = "IDC reports global PC shipments of 262.7 million units in 2024, an annual increase of 1%."


def _forecast(text, *ids):
    return _claim(text, *ids, basis="forecast")


def _plan(question, store, *claims):
    return build_statement_plan(_run(question, store, *claims))


def test_dev_10_shows_the_idc_figure_once_and_not_as_a_forecast():
    state = _run(PC, [IDC_PAGE], _claim(IDC, "E1"), _forecast(IDC.rstrip("."), "E1"))
    assert _answer(state).count("262.7 million") == 1
    assert "(forecast" not in _answer(state)


def test_dev_09_shows_the_rho_motion_figure_only_as_an_actual():
    store = [
        _item("E6", "rhomotion.com", "Rho Motion today revealed that 17.1 million units of EV sales were sold in 2024."),
        _item("E2", "medium.com", "According to Rho Motion, 17.1 million electric passenger cars will be sold worldwide in 2024."),
    ]
    actual = _claim("Rho Motion states that 17.1 million electric cars were sold worldwide in 2024.", "E6")
    forecast = _forecast("Rho Motion projects global electric vehicle sales in 2024 at 17.1 million units.", "E2")
    for claims in ([actual, forecast], [forecast, actual]):
        plan = _plan(CARS, store, *claims)
        assert [s.is_forecast for s in plan.statements if s.label != "not_found"] == [False]


@pytest.mark.parametrize("forecast", [
    "Gartner reports global PC shipments of 262.7 million units in 2024, an annual increase of 1%.",  # organization
    "IDC reports global PC production of 262.7 million units in 2024, an annual increase of 1%.",  # metric
    "IDC reports global PC shipments of 261.4 million units in 2024, an annual increase of 1%.",  # figure
])
def test_a_forecast_that_differs_in_anything_stays(forecast):
    page = _item("E2", "idc.com", forecast.replace(" reports global", " forecasts that global").replace(" of ", " could reach ", 1))
    plan = _plan(PC, [IDC_PAGE, page], _claim(IDC, "E1"), _forecast(forecast, "E2"))
    assert len([s for s in plan.statements if s.is_forecast]) == 1


def test_a_forecast_for_another_year_stays():
    assert _repeats_actual(_forecast(IDC, "E1"), _claim(IDC, "E1"))
    assert not _repeats_actual(_forecast(IDC.replace("2024", "2025"), "E1"), _claim(IDC, "E1"))


def test_a_withheld_actual_does_not_hide_the_forecast():
    empty = _item("E3", "crn.com", "IDC published its report for 2024.")
    plan = _plan(PC, [empty, IDC_PAGE], _claim(IDC, "E3"), _forecast(IDC.rstrip("."), "E1"))
    assert [s.is_forecast for s in plan.statements if s.label not in ("not_found", "withheld")] == [True]


# --- 2. The answer says what we could not confirm, never what a source lacks ---

def _texts(value):
    if isinstance(value, str):
        return [value]
    return [text for part in (value.values() if isinstance(value, dict) else value) for text in _texts(part)]


def test_no_gap_caveat_or_note_claims_what_a_source_lacks():
    words = WORDING["en"]
    texts = _texts([words[key] for key in ("notes", "gaps", "withheld", "misattributed_unnamed", "caveats")])
    for phrase in ("does not", "do not", "anything usable", "could not find", "found no"):
        assert not [text for text in texts if phrase in text]


def test_the_withheld_and_missing_lines_say_could_not_confirm():
    words = WORDING["en"]
    checked = [*words["withheld"]["not_on_page"], *words["withheld"]["figure_not_in_source"], *words["withheld"]["misattributed"]]
    checked += [words["gaps"][key] for key in ("missing_organization", "missing_figure", "missing_growth", "unanswered_part", "not_answered")]
    assert all("could not confirm" in text for text in checked)


# --- 3. A date is neither a figure nor an organization ---

@pytest.mark.parametrize("text", [
    "the May 30, 2025 estimates", "the 30 May 2025 estimates", "on May 30,2025", "on 30th May", "on Dec. 3, 2024", "on 5-7 February 2025",
    "the May 30 estimates",
])
def test_the_day_of_a_date_is_not_a_figure(text):
    assert figures_in(text) == []


@pytest.mark.parametrize(("text", "values"), [
    ("In May 30 million units were sold", [30e6]),
    ("In March 20% of sales were electric", [20]),
    ("In March 12,500 units were sold", [12500]),
    ("In May 30-40 million units were sold", [30e6, 40e6]),
    ("Sales may 30 times double", [30]),
    ("Growth was 6.5% on May 30, 2025", [6.5]),
])
def test_real_figures_near_a_month_are_still_read(text, values):
    assert [figure.value for figure in figures_in(text)] == values


def test_a_wrong_date_is_still_caught():
    assert missing_dates("on May 30, 2025", "Released 30 May 2025") == []
    assert missing_dates("on May 30, 2025", "Published 2025-05-30") == []
    assert missing_dates("on May 30, 2025", "Released May 29, 2025") == ["May 30"]
    assert missing_figures("It was 6.5% on May 30, 2025", "It was 6.5% on May 29, 2025") == ["May 30"]


def test_a_month_is_not_an_organization():
    assert attributed_organizations("GDP grew by 6.5% according to the May 30, 2025 estimates.") == []
    assert attributed_organizations("GDP grew by 6.5% according to MoSPI.") == ["MoSPI"]


GDP = "What was India's real GDP growth rate in FY 2024-25 according to the provisional estimates of May 2025?"
GDP_QUOTE = "The Indian economy, measured by Real GDP at Constant (2011-12) Prices, is estimated to have grown by 6.5% in FY 2024-25."
GDP_PAGE = EvidenceItem(
    id="E2", url="https://www.canarabank.bank.in/gdp", normalized_url="https://www.canarabank.bank.in/gdp", domain="canarabank.bank.in",
    title="<u>May 30,2025</u>", content=f"India\u2019s Real GDP Grows 6.5% as per provisional estimate. {GDP_QUOTE}", rank=1, retrieved_at="now",
)


@pytest.mark.parametrize(("day", "accepted"), [("May 30, 2025", True), ("30 May 2025", True), ("May 29, 2025", False)])
def test_dev_05_the_rejected_draft_is_now_accepted_but_a_wrong_date_is_not(day, accepted):
    sentence = ShallowSentence.model_validate({
        "text": f"India's real GDP grew by 6.5% in FY 2024-25 according to the {day} provisional estimates.",
        "quotes": [{"evidence_id": "E2", "text": GDP_QUOTE}],
    })
    statement, problems = _checked(sentence, {"E2": GDP_PAGE}, GDP)
    assert (statement is not None) is accepted, problems


def test_the_limitations_are_recorded():
    readme = (Path(__file__).parents[2] / "README.md").read_text(encoding="utf-8")
    for name in ("Quarterly totals", "Softened limits", "Results vary between runs", "Slow local ranking"):
        assert f"- **{name}:**" in readme
