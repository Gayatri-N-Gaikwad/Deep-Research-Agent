"""Offline tests: a stored page that a later search returns with other text keeps both texts under one ID."""

import pytest

from research_agent.evidence_models import EvidenceInput
from research_agent.nodes.evidence_store import add_evidence, normalize_url
from research_agent.nodes.refinement_search import detect_evidence_changes
from research_agent.refinement_models import RefinementQuery
from research_agent.source_origins import count_origins
from research_agent.tests.live_replay import PC, load_run, run_items

URL = "https://www.idc.com/getdoc.jsp?containerId=prUS53061925"
TRACKED = f"{URL}&_gl=1%2A1gbzf7c%2A_up%2AMQ..%2A_ga%2ANDE3"
TABLE = "| Lenovo | 16.9 | 24.5% |"
TOTAL = "For the full year, PC vendors shipped 262.7 million PCs, up 1% from 2023."


def _page(content, url=URL, query="q", rank=1):
    return EvidenceInput(url=url, title="PC", content=content, matched_sub_queries=[query], rank=rank, retrieved_at="now")


def _store(first, second, batch=1, url=TRACKED):
    return add_evidence(add_evidence([], [_page(first)]), [_page(second, url)], batch_index=batch)


def test_the_tracking_code_does_not_make_a_new_page():
    assert normalize_url(TRACKED) == normalize_url(URL)
    assert normalize_url(f"{URL}&_global=1") != normalize_url(URL)


def test_both_texts_are_kept_newest_first_under_one_id_and_one_origin():
    store = _store(TABLE, TOTAL)
    assert [item.id for item in store] == ["E1"]
    assert store[0].content == f"{TOTAL} [...] {TABLE}"
    assert store[0].batch_index == 0 and count_origins(store) == 1


def test_only_text_that_is_really_new_is_added():
    store = _store(f"Intro. [...] {TABLE}", f"{TOTAL} [...] {TABLE} [...] Intro.")
    assert store[0].content == f"{TOTAL} [...] Intro. [...] {TABLE}"


@pytest.mark.parametrize("second", [TABLE, f"  {TABLE}\n", "", "16.9 | 24.5%"])
def test_a_page_that_brings_nothing_new_is_unchanged(second):
    assert _store(TABLE, second)[0].content == TABLE


def test_the_same_page_twice_in_one_round_is_not_joined():
    assert _store(TABLE, TOTAL, batch=0)[0].content == TABLE


def test_a_page_with_new_text_counts_as_new_evidence_even_with_known_tags():
    plan = [RefinementQuery(
        query="r", trigger="uncovered", target="q", target_sub_query="q", strategy="reformulate", rationale="x",
    )]
    before = add_evidence([], [_page(TABLE)])
    tagged = _page(TOTAL, TRACKED).model_copy(update={"matched_sub_queries": ["r", "q"]})
    assert detect_evidence_changes(before, add_evidence(before, [tagged], 1), plan) == ({"r": ["E1"]}, 0, 1)
    same = tagged.model_copy(update={"content": TABLE})
    assert detect_evidence_changes(before, add_evidence(before, [same], 1), plan) == ({"r": []}, 0, 0)


def test_the_live_idc_page_now_shows_the_full_year_total():
    run = load_run(PC)
    first = [item for item in run_items(run) if item.batch_index == 0]
    returned = next(
        page for results in run["search_results"].values() for page in results
        if "_gl=" in page["url"] and "262.7 million" in page["content"]
    )
    store = add_evidence(first, [_page(returned["content"], returned["url"])], batch_index=1)
    e12 = next(item for item in store if item.id == "E12")
    assert len(store) == len(first)
    assert "262.7 million" in e12.content[:1000] and "2024 Shipments" in e12.content
