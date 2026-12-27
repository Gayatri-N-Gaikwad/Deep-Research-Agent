"""Offline tests for the benchmark, its metrics and the live evaluation script. No API is called."""

from collections import Counter
import json
from pathlib import Path
import re

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
import pytest

from research_agent.answer_models import Citation, FinalAnswer
from research_agent.evaluation import benchmark as bench
from research_agent.evaluation import metrics
from research_agent.nodes.synthesis import synthesize
from research_agent.state import create_initial_state
from research_agent.tests.live_replay import EV_SECOND, NORWAY, PC, PC_SECOND, load_run, replay_run
from research_agent.tests.test_citation_validator import FIXTURES
from research_agent.tests.test_stage7_signoff import _item
from research_agent.tests.test_statement_policy import _c, _state
from scripts import run_live_evaluation as live

BENCHMARK = bench.load_benchmark()
QUERIES = {query.id: query for query in BENCHMARK.queries}
REPO = Path(__file__).resolve().parents[2]


# --- The benchmark file ---

def test_size_routes_and_splits():
    assert Counter(q.split for q in BENCHMARK.queries) == {"dev": 12, "test": 24}
    assert Counter(q.route for q in BENCHMARK.queries) == {"direct": 8, "shallow": 10, "deep": 18}
    for split in ("dev", "test"):
        assert {q.route for q in BENCHMARK.queries if q.split == split} == {"direct", "shallow", "deep"}


def test_required_cases_are_in_both_splits():
    for split in ("dev", "test"):
        cases = {case for q in BENCHMARK.queries if q.split == split for case in q.cases}
        assert {"metric_mismatch", "year_mismatch", "why", "vendor_table", "contradictory", "thin"} <= cases
    everywhere = Counter(case for q in BENCHMARK.queries for case in q.cases)
    assert everywhere["contradictory"] >= 4 and everywhere["thin"] >= 4


def _used_queries():
    """Every question in a prompt, script, test, README or saved run."""
    files = [p for folder in ("research_agent", "scripts") for p in (REPO / folder).rglob("*.py")]
    texts = [p.read_text(encoding="utf-8") for p in [*files, REPO / "README.md"] if p != Path(__file__).resolve()]
    used = {m.strip(' "') for text in texts for m in re.findall(r"[A-Z][^\"\n?]{8,200}\?", text)}
    used |= {m for text in texts for m in re.findall(r"\"((?:Compare|Summarize|Analyze|Define|Convert)[^\"\n]{8,200})\"", text)}
    for path in (REPO / "research_agent/tests/fixtures").rglob("*.json"):
        saved = json.loads(path.read_text(encoding="utf-8"))
        used |= {saved.get("raw_query") or "", *(saved.get("sub_queries") or [])}
    return used - {""}


def test_no_query_used_in_development_is_in_the_test_split():
    used = _used_queries()
    assert "What is 15 times 12?" in used and load_run(NORWAY)["raw_query"] in used
    assert bench.leaks(BENCHMARK, used) == []


@pytest.mark.parametrize("query", [
    "What is 15% of 240?", "What is the RBI repo rate now?", "Which country had more EV sales, Sweden or Denmark?",
    "Compare PC shipments by IDC and Gartner in 2023", "In 2024, which country had a higher new car EV share: Germany or Norway?",
    "How many smartphones were shipped in 2025?",
])
def test_a_development_query_or_topic_in_the_test_split_is_found(query):
    changed = [q.model_copy(update={"query": query}) if q.id == "test-01" else q for q in BENCHMARK.queries]
    assert bench.leaks(BENCHMARK.model_copy(update={"queries": changed}), _used_queries())


def test_every_saved_run_is_a_dev_query():
    dev = {q.query for q in BENCHMARK.queries if q.split == "dev"}
    dev |= {text for q in BENCHMARK.queries if q.split == "dev" for text in q.earlier}  # reworded since
    assert {load_run(p.name)["raw_query"] for p in (REPO / "research_agent/tests/fixtures/live_runs").glob("*.json")} <= dev


def test_a_query_without_facts_must_be_one_that_nobody_can_answer():
    assert all(q.facts or "abstain" in q.expected for q in BENCHMARK.queries)
    with pytest.raises(ValueError, match="no reference fact"):
        bench.Query(id="x", split="dev", route="deep", query="q")


# --- The checklist: only the user's tick verifies a fact ---

def _tick(text, *fact_ids):
    for fact_id in fact_ids:
        assert f"- [ ] {fact_id}: " in text
        text = text.replace(f"- [ ] {fact_id}: ", f"- [x] {fact_id}: ")
    return text


BLANK = bench.render_checklist(BENCHMARK)
ALL_TICKED = BLANK.replace("- [ ] ", "- [x] ")


def test_a_new_checklist_verifies_nothing_and_lists_every_fact_once_with_its_source():
    assert bench.verified_facts(BENCHMARK, BLANK) == set()
    facts = {fact.id: fact for query in BENCHMARK.queries for fact in query.facts}
    for fact in facts.values():
        assert BLANK.count(f"- [ ] {fact.id}: {fact.text}") == 1
        assert all(source in BLANK for source in [*fact.sources, *(value.source for value in fact.values)])


def test_a_tick_verifies_that_fact_only_and_notes_are_allowed():
    text = _tick(BLANK, "F04").replace("Note:", "Note: I checked page 2", 1)
    assert bench.verified_facts(BENCHMARK, text) == {"F04"}


def test_a_tick_does_not_survive_a_change_of_the_fact():
    text = _tick(BLANK, "F04").replace("6.25%", "6.50%")
    with pytest.raises(ValueError, match="F04"):
        bench.verified_facts(BENCHMARK, text)


def test_rewriting_the_checklist_keeps_ticks_and_notes():
    text = _tick(BLANK, "F04")
    head, tail = text.split("- [ ] F05: ")
    text = f"{head}- [ ] F05: {tail.replace('  - Note:', '  - Note: page says 6.4%', 1)}"
    assert bench.updated_checklist(BENCHMARK, text) == text


def test_a_missing_fact_or_odd_mark_fails_loudly():
    with pytest.raises(ValueError, match="F04"):
        bench.verified_facts(BENCHMARK, BLANK.replace("- [ ] F04: ", "- F04: "))


def test_the_saved_checklist_matches_the_benchmark():
    text = bench.CHECKLIST_PATH.read_text(encoding="utf-8")
    ticked = bench.verified_facts(BENCHMARK, text)
    assert bench.verified_facts(BENCHMARK, bench.render_checklist(BENCHMARK, ticked)) == ticked


def test_unverified_facts_are_refused():
    with pytest.raises(bench.UnverifiedFactsError, match="F04"):
        bench.require_verified([QUERIES["dev-04"]], set())
    bench.require_verified([QUERIES["dev-04"]], {"F04"})


# --- Matching ---

@pytest.mark.parametrize(("groups", "text", "expected"), [
    ([["IDC"], ["262.7 million"]], "IDC counted 262.70 million PCs", True),
    ([["IDC"], ["262.7 million"]], "Gartner counted 262.7 million PCs", False),
    ([["36"]], "It is 136.", False), ([["36"]], "It is 36.", True), ([["4%"]], "It grew 6.4%", False),
    ([["2.2%"]], "2.2 percent", True), ([["1989"]], "It fell in 1989.", True), ([["1.6"]], "1.60 \u00b0C", True),
    ([["DRC"]], "the drcx mine", False), ([["ship*"]], "PC shipments", True), ([["ship*"]], "a worship", False), ([["re:Italy\\b.*\\bfaster"]], "Italy grew faster", True),
])
def test_matching(groups, text, expected):
    assert bench.matches(groups, text) is expected


FACTS = {fact.id: fact for query in BENCHMARK.queries for fact in query.facts}
_OTHER_YEAR = str.maketrans({"2": "7", "3": "7", "4": "7", "5": "7", "9": "7"})
DATED = [f.id for f in FACTS.values() if re.search(r"\b20\d\d\b", f.text)]


@pytest.mark.parametrize("fact_id", DATED)
def test_the_right_figure_for_another_year_is_not_the_fact(fact_id):
    fact = FACTS[fact_id]
    other = re.sub(r"\b20\d\d\b", lambda year: "20" + year.group()[2:].translate(_OTHER_YEAR), fact.text)
    assert bench.states(fact, fact.text) and not bench.states(fact, other)


@pytest.mark.parametrize(("start", "text"), [
    ("IDC reports 262.7", "IDC reports 262.7 million smartphones shipped in 2024."),
    ("Tesla produced", "Tesla delivered 1,845,985 vehicles in 2023."),
    ("BYD sold", "BYD produced 4.27 million vehicles in 2024."),
    ("Airbus delivered", "Airbus won orders for 766 commercial aircraft in 2024."),
    ("Spotify had", "Spotify had 675 million paying subscribers in Q4 2024."),
    ("TSMC had", "TSMC had 67.1% of the foundry market in Q3 2024."),
    ("The IEA reports about 700", "The IEA reports about 700 TWh of renewable power added in 2024."),
    ("The WMO", "The WMO puts 2024 at about 1.55 \u00b0F above the 1850-1900 level."),
    ("The WMO", "The WMO puts 2024 at about 1.55 \u00b0C above the 1951-1980 level."),
    ("Consumer prices in Germany", "GDP in Germany rose 2.2% in 2024."),
    ("The RBI", "The RBI cut its reverse repurchase rate to 6.25% on 7 February 2025."),
    ("Spain's GDP", "Unemployment in Spain was 3.5% in 2024."),
])
def test_the_right_figure_with_another_unit_metric_or_period_is_not_the_fact(start, text):
    [fact] = [fact for fact in FACTS.values() if fact.text.startswith(start)]
    assert not bench.states(fact, text)


@pytest.mark.parametrize(("start", "text"), [
    ("Spain's GDP", "Spain's economy grew by 3.2% in 2024 [E1]."), ("Spain's GDP", "Spanish GDP growth reached 3.7 percent in 2024."),
    ("Battery-electric cars were 88.9%", "In Norway, 89% of new cars sold in 2024 were fully electric."),
    ("India's real GDP", "Real GDP growth was 6.5% in FY25."), ("The WMO", "WMO: 2024 was 1.55\u00b0C above pre-industrial levels."),
    ("IRENA", "IRENA said renewable capacity grew by 585 gigawatts in 2024."),
    ("Canada", "On January 1, 2025, Canada's population reached 41.5 million."),
])
def test_other_wordings_of_a_fact_are_recognized(start, text):
    [fact] = [fact for fact in FACTS.values() if fact.text.startswith(start)]
    assert bench.states(fact, text)


def test_facts_and_forbidden_claims_of_the_benchmark_do_not_contradict_each_other():
    for query in BENCHMARK.queries:
        for fact in query.facts:
            assert bench.states(fact, fact.text), fact.id
            assert not metrics.violations(fact.text, query), fact.id


@pytest.mark.parametrize(("query_id", "text", "is_wrong"), [
    ("dev-11", "Germany (13.5%) was higher than Norway (88.9%) in 2024 [E1].", True),
    ("dev-11", "Compared with Germany (13.5%), the share was higher in Norway [E1].", False),
    ("dev-10", "Gartner reported 62.5 million PCs worldwide [E1].", True),
    ("dev-10", "Gartner reported that Lenovo shipped 62.5 million PCs worldwide [E1].", False),
    ("test-19", "Canalys reported 13.6 million tablets worldwide [E1].", True),
    ("test-19", "Apple shipped 13.6 million tablets worldwide [E1].", False),
])
def test_forbidden_claims(query_id, text, is_wrong):
    assert bool(metrics.violations(text, QUERIES[query_id])) is is_wrong


def test_f48_was_removed_with_its_reason_and_nothing_took_its_place():
    """Nobody could open a source for it. The number stays unused, so an old tick cannot verify another fact."""
    query = QUERIES["dev-07"]
    assert "F48" not in FACTS and [fact.id for fact in query.facts] == ["F06", "F07", "F49"]
    assert "EV Volumes" in query.query and "F48" in query.note and "could not be verified" in query.note
    assert "17.29" not in bench.BENCHMARK_PATH.read_text(encoding="utf-8")
    assert query.note in bench.CHECKLIST_PATH.read_text(encoding="utf-8")


# --- Facts with more than one accepted value ---

def _fact(start):
    [fact] = [fact for fact in FACTS.values() if fact.text.startswith(start)]
    return fact


def _size(figure):
    number, unit = re.fullmatch(r"([\d.,]+)\s*(.*)", figure).groups()
    scale = {"million": 10**6, "billion": 10**9}.get(unit, 1)
    decimals = len(number.partition(".")[2])
    return float(number.replace(",", "")) * scale, scale / 10**decimals


def test_two_different_values_are_never_accepted_without_a_release_for_each():
    """Alternatives inside one value may only be the same figure, rounded."""
    is_figure = re.compile(r"(?!(?:19|20)\d\d$)[\d.,]+\s*(?:%|million|billion|GW|\u00b0C)?")
    for fact in FACTS.values():
        for group in [*fact.match, *(value.match for value in fact.values)]:
            sizes = [_size(alternative) for alternative in group if is_figure.fullmatch(alternative)]
            exact = min(sizes, key=lambda size: size[1], default=None)
            assert all(abs(size - exact[0]) < step * 1.0001 for size, step in sizes if step > exact[1]), (fact.id, group)


def test_every_accepted_value_has_a_release_date_and_an_address():
    several = [fact for fact in FACTS.values() if fact.values]
    assert {"Spain's GDP", "Italy's GDP"} <= {fact.text[:11] for fact in several}
    for fact in several:
        for value in fact.values:
            assert re.fullmatch(r"20\d\d-\d\d-\d\d", value.released) and value.source.startswith("https://")
    with pytest.raises(ValueError, match="released"):
        bench.Value(match=["3.7%"], source="https://www.ine.es", official=True)


def test_no_accepted_value_is_logged_as_another_one():
    for fact in FACTS.values():
        for value in fact.values:
            for wording in value.match:
                only = fact.model_copy(update={"match": []})
                assert [v.match[0] for v in bench.matched_values(only, f"It was {wording}.")] == [value.match[0]], (fact.id, wording)


def test_a_value_without_an_official_source_is_marked_in_the_checklist():
    unofficial = [(fact, value) for fact in FACTS.values() for value in fact.values if not value.official]
    assert {fact.text[:6] for fact, _ in unofficial} == {"France", "Cocoa ", "Canaly"}
    assert BLANK.count("NOT OFFICIAL") == len(unofficial) + 1  # and the explanation at the top


def test_a_tick_does_not_survive_a_change_of_a_release():
    fact = _fact("Spain's GDP")
    text = _tick(BLANK, fact.id).replace("released 2026-09-18", "released 2026-09-19")
    with pytest.raises(ValueError, match=fact.id):
        bench.verified_facts(BENCHMARK, text)


@pytest.mark.parametrize(("text", "matched"), [
    ("Spain's GDP grew 3.7% in 2024 [E1].", ["3.7%"]), ("Spain's economy grew by 3.2 percent in 2024 [E1].", ["3.2%"]),
    ("Spain's GDP growth in 2024 was raised from 3.5% to 3.7% [E1].", ["3.7%", "3.5%"]),
    ("Spain's GDP grew 3.4% in 2024 [E1].", []), ("Spain's GDP grew 3.7% in 2025 [E1].", []),
])
def test_the_log_names_the_value_an_answer_matched(text, matched):
    fact = _fact("Spain's GDP")
    query = next(q for q in BENCHMARK.queries if fact in q.facts)
    log = [entry for entry in metrics.fact_log(_record(query.id, text, {"E1": "x"}), query) if entry.fact_id == fact.id]
    assert [entry.value for entry in log] == (matched or [""]) and all(entry.found == bool(matched) for entry in log)
    for entry in log if matched else ():
        value = next(v for v in fact.values if v.match[0] == entry.value)
        assert (entry.released, entry.source, entry.official) == (value.released, value.source, True)


# --- Metrics, each on a good and a bad answer ---

def _record(query_id, text, pages, *, generator="groq", route="deep", caveats=(), conflicts=(), tier="reputable", **extra):
    return metrics.AnswerRecord(
        query_id=query_id,
        final=FinalAnswer(
            text=text, route=route, language="en", generator=generator, confidence="low", caveats=list(caveats),
            citations={eid: Citation(title="t", url=f"https://{eid}.com", tier=tier) for eid in pages},
        ),
        evidence=dict(pages), conflicts=list(conflicts), **extra,
    )


PAGES = {"E1": "IDC: 262.7 million PCs shipped in 2024.", "E2": "Gartner: 245.3 million PCs shipped in 2024."}
GOOD = "IDC reported 262.7 million PCs shipped in 2024 [E1].\nGartner reported 245.3 million PCs shipped in 2024 [E2].\nWe could not confirm an explanation for the difference."
PC_QUERY = QUERIES["dev-10"]


def _rates(record, query=PC_QUERY):
    return {name: count.rate for name, count in metrics.score(record, query).items()}


def test_a_good_answer_scores_full_marks():
    rates = _rates(_record("dev-10", GOOD, PAGES))
    for name in ("citation_validity", "sentence_coverage", "number_grounding", "key_fact_recall", "expected_behavior", "route"):
        assert rates[name] == 1.0, name
    assert rates["must_not_claim"] == 0.0 and rates["conflict_surfacing"] is None


@pytest.mark.parametrize(("metric", "text", "rate"), [
    ("citation_validity", "IDC reported 262.7 million PCs [E1][E9].", 0.5),
    ("sentence_coverage", "IDC reported 262.7 million PCs [E1].\nThe market is healthy.", 0.5),
    ("number_grounding", "IDC reported 262.7 million PCs, up 9% [E1].", 0.5),
    ("key_fact_recall", "IDC reported 262.7 million PCs shipped in 2024 [E1].", 0.5),
    ("must_not_claim", "Gartner reported 62.5 million PCs worldwide [E2].", 0.5),
    ("expected_behavior", "IDC reported 262.7 million PCs [E1].", 0.0),
])
def test_each_metric_sees_a_bad_answer(metric, text, rate):
    assert _rates(_record("dev-10", text, PAGES))[metric] == rate


def test_a_figure_in_a_gap_line_or_caveat_does_not_count_as_found():
    text = "We could not confirm an actual figure for IDC 262.7 million."
    assert _rates(_record("dev-10", text, {}))["key_fact_recall"] == 0.0


def test_a_wrong_route_is_counted():
    assert _rates(_record("dev-10", GOOD, PAGES, route="shallow"))["route"] == 0.0


def test_conflict_surfacing():
    sides = [metrics.ConflictSides(supporting=["E1"], contradicting=["E2"])]
    assert _rates(_record("dev-10", "Sources disagree. IDC: \u201c262.7 million\u201d. [E1][E2]", PAGES, conflicts=sides))["conflict_surfacing"] == 1.0
    assert _rates(_record("dev-10", GOOD, PAGES, conflicts=sides))["conflict_surfacing"] == 0.0


def test_hedging_of_weak_sources():
    hedged = "According to a.com: IDC reported 262.7 million PCs [E1] (source quality not established)."
    assert _rates(_record("dev-10", hedged, PAGES, tier="unrated"))["hedging"] == 1.0
    assert _rates(_record("dev-10", "IDC reported 262.7 million PCs [E1].", PAGES, tier="unrated"))["hedging"] == 0.0
    assert _rates(_record("dev-10", GOOD, PAGES))["hedging"] is None


COMPARED = "Based on these figures, {} (88.9%) was higher than {} (13.5%) in 2024 [E1]."


@pytest.mark.parametrize(("query_id", "text", "rate"), [
    ("dev-11", COMPARED.format("Norway", "Germany"), 1.0),
    ("dev-11", COMPARED.format("Germany", "Norway"), 0.0),
    ("dev-11", "Norway had 88.9% [E1].", 0.0),
    ("dev-12", "Tesla produced 1.85 million cars in 2023 [E1].", 1.0),
    ("dev-12", COMPARED.format("BYD", "Tesla"), 0.0),
    ("dev-06", "We could not confirm an answer to this question.", 1.0),
    ("dev-06", "According to a.com: She announced a target of $300 billion [E1].", 0.0),
])
def test_expected_behavior(query_id, text, rate):
    assert _rates(_record(query_id, text, {"E1": "x"}), QUERIES[query_id])["expected_behavior"] == rate


def test_a_reason_or_an_admitted_gap_answers_a_why_question():
    query = QUERIES["test-17"]
    reason = "Cocoa prices rose because of bad weather in Ivory Coast [E1]."
    assert _rates(_record(query.id, reason, {"E1": reason}), query)["expected_behavior"] == 1.0
    assert _rates(_record(query.id, "Cocoa passed $12,000 [E1].", {"E1": "$12,000"}), query)["expected_behavior"] == 0.0


def test_a_direct_answer_needs_no_citation():
    record = _record("dev-01", "From model knowledge, not checked against sources:\n15% of 240 is 36.", {}, route="direct", generator="direct")
    rates = _rates(record, QUERIES["dev-01"])
    assert rates["sentence_coverage"] is None and rates["key_fact_recall"] == 1.0


def test_summary_is_overall_by_generator_and_by_route():
    good = _record("dev-10", GOOD, PAGES, latency_s=10.0, searches=5, tokens=1000)
    bad = _record("dev-10", "IDC reported 9 million PCs [E1].", PAGES, generator="template", latency_s=30.0, searches=3)
    summary = metrics.summarize([good, bad], QUERIES)
    kinds = {"case: contradictory", "case: why", "case: vendor_table"}
    assert set(summary) == {"all", "generator: groq", "generator: template", "route: deep", *kinds}
    assert summary["generator: groq"]["key_fact_recall"] == 1.0 and summary["all"]["key_fact_recall"] == 0.5
    assert summary["all"]["template_fallback"] == 0.5
    assert (summary["all"]["median_latency_s"], summary["all"]["searches"], summary["all"]["tokens"]) == (20.0, 8, 1000)


def test_gates():
    assert metrics.gate_failures([_record("dev-10", GOOD, PAGES)], QUERIES) == []
    bad = _record("dev-10", "Gartner reported 62.5 million PCs worldwide [E2].", PAGES)
    failed = " ".join(metrics.gate_failures([bad], QUERIES))
    assert "dev-10" in failed and "number_grounding" in failed and "must_not_claim" in failed


# --- Offline gates: saved and handmade cases through the real policy, template and validator ---

SQ = "s"
CASES = {
    **FIXTURES,
    **{name: (lambda name=name: replay_run(name)) for name in (EV_SECOND, PC, PC_SECOND, NORWAY)},
    "conflict": lambda: _state(
        [_c("Sales reached 17 million in 2024", ids=("E1",), status="contradicted", against=("E2",))],
        store=[_item(1, "reuters.com", "Sales reached 17 million in 2024."), _item(2, "bbc.com", "Sales reached 14 million in 2024.")]),
    "withheld figure": lambda: _state(
        [_c("Sales reached 99 million in 2024", ids=("E1",))], store=[_item(1, "reuters.com", "Sales reached 17 million in 2024.")]),
    "mismatched years": lambda: _state(
        [_c("Spain had 94 million tourists in 2024", ids=("E1",), sub_query=SQ), _c("Italy had 57 million tourists in 2023", ids=("E2",), sub_query=SQ)],
        store=[_item(1, "reuters.com", "Spain had 94 million tourists in 2024."), _item(2, "bbc.com", "Italy had 57 million tourists in 2023.")],
        raw_query="Which had a higher number of tourists, Spain or Italy?", sub_queries=(SQ,)),
}


@pytest.mark.parametrize("name", CASES)
def test_offline_gates(name, monkeypatch):
    from research_agent import synthesis_config
    monkeypatch.setattr(synthesis_config, "SYNTHESIS_TEMPLATE_ONLY", True)
    state = CASES[name]()
    query = next((q for q in BENCHMARK.queries if state["raw_query"] in (q.query, *q.earlier)), None)
    query = query or PC_QUERY.model_copy(update={"id": name, "query": state["raw_query"], "expected": []})
    record = metrics.record_from_state(query.id, {**state, "final_answer": synthesize(state)})
    assert metrics.gate_failures([record], {query.id: query}) == []
    assert (name in ("contradiction", "conflict")) <= bool(record.conflicts)


# --- The live script ---

class FakeApp:
    """Stands in for the graph; answers with a fixed text, or fails."""

    def __init__(self, failures=()):
        self.failures, self.asked, self.folders = set(failures), [], []

    def invoke(self, state, config=None):
        import os
        self.asked.append(state["raw_query"])
        self.folders.append(os.environ["RESEARCH_CACHE_DIR"])
        folder = Path(self.folders[-1])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "search-1.json").write_text("{}", encoding="utf-8")
        GenericFakeChatModel(messages=iter([AIMessage("ok", usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
                                                      response_metadata={"model_name": "fake"})])).invoke("hi")
        if state["raw_query"] in self.failures:
            raise RuntimeError("quota gsk_abcdefghijklmnop")
        return {**state, "difficulty": "direct", "evidence_store": [], "final_answer": FinalAnswer(
            text="From model knowledge, not checked against sources:\n36", route="direct", language="en", generator="direct", confidence="medium")}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run the script with every fact ticked, a fake graph and no waiting."""
    checklist = tmp_path / "checklist.md"
    checklist.write_text(ALL_TICKED, encoding="utf-8")
    monkeypatch.setattr(bench, "CHECKLIST_PATH", checklist)
    monkeypatch.setattr(live, "load_dotenv", lambda *_: None)
    monkeypatch.setattr(live, "missing_keys", lambda: [])
    output = tmp_path / "out"

    def _run(*args, app=None, split="dev"):
        app = app or FakeApp()
        code = live.main(["--split", split, "--output", str(output), *args], build_app=lambda: app, sleep=lambda _: None)
        return code, app
    _run.output, _run.checklist = output, checklist
    return _run


def test_nothing_runs_without_confirm_live(run, capsys):
    code, app = run()
    assert (code, app.asked) == (0, []) and "No call was made" in capsys.readouterr().out
    assert not run.output.exists()


def test_unverified_facts_stop_the_run_before_any_call(run, capsys):
    run.checklist.write_text(BLANK, encoding="utf-8")
    code, app = run("--confirm-live")
    assert (code, app.asked) == (1, []) and "F04" in capsys.readouterr().out


def test_the_test_split_needs_its_own_flag(run):
    code, app = run("--confirm-live", split="test")
    assert (code, app.asked) == (1, [])
    code, app = run("--confirm-live", "--tuning-finished", "--limit", "1", split="test")
    assert (code, app.asked) == (0, [QUERIES["test-01"].query])


def test_output_inside_the_repository_is_refused(run, capsys):
    app = FakeApp()
    code = live.main(["--split", "dev", "--output", str(REPO / "out"), "--confirm-live"], build_app=lambda: app)
    assert (code, app.asked) == (1, []) and "outside the repository" in capsys.readouterr().out


def test_a_run_saves_each_answer_with_costs_and_resumes(run):
    code, first = run("--confirm-live", "--limit", "2")
    assert code == 0 and len(first.asked) == 2 and len(set(first.folders)) == 2
    saved = json.loads((run.output / "answers/dev-01.json").read_text(encoding="utf-8"))
    assert (saved["record"]["searches"], saved["record"]["tokens"]) == (1, 7)
    assert saved["facts"] == [{"fact_id": "F01", "found": True, "value": "", "released": "", "source": "calculation", "official": None}]
    assert saved["state"]["raw_query"] == QUERIES["dev-01"].query
    _, second = run("--confirm-live", "--limit", "2")
    assert second.asked == [QUERIES["dev-03"].query, QUERIES["dev-04"].query]


def test_a_failure_is_recorded_without_secrets_and_tried_again(run):
    code, _ = run("--confirm-live", "--limit", "1", app=FakeApp(failures=[QUERIES["dev-01"].query]))
    text = (run.output / "failures.log").read_text(encoding="utf-8")
    assert code == 1 and "dev-01" in text and "gsk_" not in text
    _, again = run("--confirm-live", "--limit", "1")
    assert again.asked == [QUERIES["dev-01"].query]


def test_three_failures_in_a_row_stop_the_run(run):
    code, app = run("--confirm-live", app=FakeApp(failures=[q.query for q in BENCHMARK.queries]))
    assert code == 1 and len(app.asked) == 3


def test_the_callers_cache_folder_is_restored(run, monkeypatch):
    import os
    monkeypatch.setenv("RESEARCH_CACHE_DIR", "mine")
    run("--confirm-live", "--limit", "1")
    assert os.environ["RESEARCH_CACHE_DIR"] == "mine"


def test_report_and_grading_sheet_make_no_calls_and_keep_grades(run):
    run("--confirm-live", "--limit", "3")
    code, app = run("--report")
    assert (code, app.asked) == (0, [])
    assert "key_fact_recall" in (run.output / "report_dev.md").read_text(encoding="utf-8")
    assert "| dev-01 | F01 | found |" in (run.output / "report_dev.md").read_text(encoding="utf-8")
    sheet = run.output / "grading_dev.md"
    assert sheet.read_text(encoding="utf-8").count("- [ ] Correct") == 3
    sheet.write_text("my grades", encoding="utf-8")
    run("--report")
    assert sheet.read_text(encoding="utf-8") == "my grades"


def test_answers_of_another_benchmark_version_are_refused(run):
    run("--confirm-live", "--limit", "1")
    path = run.output / "answers/dev-01.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"benchmark_version": "1"', '"benchmark_version": "0"'), encoding="utf-8")
    code, app = run("--confirm-live")
    assert (code, app.asked) == (1, [])


@pytest.mark.parametrize(("figure", "released"), [("6.1%", ["2025-02-11"]), ("6.4%", ["2025-01-13"]), ("6.2%", [])])
def test_both_growth_figures_that_idc_published_are_accepted_and_told_apart(figure, released):
    fact = next(f for q in BENCHMARK.queries for f in q.facts if f.id == "F50")
    found = bench.matched_values(fact, f"IDC reported that smartphone shipments grew {figure} in 2024.")
    assert [value.released for value in found] == released
    assert all(value.official for value in fact.values)


@pytest.mark.parametrize("line", [
    "We could not find anything usable from Gartner.", "We could not confirm anything from Gartner.",
    "We could not compare Norway and Germany because we found no checked figure for Norway.",
])
def test_gap_lines_of_answers_saved_with_the_old_wording_are_still_gaps(line):
    assert metrics._lines(line) == ([], [line])
