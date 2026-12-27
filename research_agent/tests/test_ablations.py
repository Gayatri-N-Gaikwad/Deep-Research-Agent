"""Task J: the offline ablations over saved runs. No model is loaded and nothing is called."""

import importlib
import json

import pytest

from research_agent.evaluation import benchmark as bench
from research_agent.evaluation.metrics import record_from_state
from research_agent.nodes.evidence_store import normalize_url
from research_agent.nodes.synthesis import synthesize
from research_agent import synthesis_config
from research_agent.tests.live_replay import PC_SECOND, load_run, replay_run
from scripts import run_ablations as ablations
from scripts import run_live_evaluation as live

hybrid_retrieval = importlib.import_module("research_agent.nodes.hybrid_retrieval")  # the package has a function of that name
BENCHMARK = bench.load_benchmark()


def _page(name, bm25_rank, semantic_rank, content="nothing"):
    return {"source_url": f"https://{name}.com", "title": name, "content": content, "sub_query": "q", "track_id": 0,
            "bm25_rank": bm25_rank, "semantic_rank": semantic_rank, "bm25_score": 1 / bm25_rank, "semantic_score": 1 / semantic_rank, "rrf_score": 0.0}


PAGES = [_page("a", 1, 4), _page("b", 2, 2), _page("c", 3, 1), _page("d", 4, 3)]


def _names(pages):
    return [page["title"] for page in pages]


@pytest.mark.parametrize("mode, order", [("BM25", "abcd"), ("semantic", "cbda"), ("hybrid k=60", "cbad"), ("hybrid k=20", "cbad")])
def test_each_ranking_orders_the_same_pages_its_own_way(mode, order):
    assert _names(ablations.RANKINGS[mode](PAGES)) == list(order)


def test_k_changes_the_order_only_when_the_two_ranks_are_far_apart():
    pages = [_page("both-middling", 15, 16), _page("one-top", 1, 60)]
    assert _names(ablations.RANKINGS["hybrid k=20"](pages))[0] == "one-top"
    assert _names(ablations.RANKINGS["hybrid k=100"](pages))[0] == "both-middling"


def test_the_ablation_ranks_exactly_like_the_pipeline():
    class Model:
        def encode(self, texts, **_):
            one = lambda text: [text.count("a") + 1.0, text.count("e") + 1.0, len(text) + 0.0]
            return one(texts) if isinstance(texts, str) else [one(text) for text in texts]

    evidence = [{"source_url": f"https://{n}.com", "title": t, "content": t * n, "sub_query": "q", "track_id": 0}
                for n, t in enumerate(["cocoa beans ", "tea leaves ", "a coffee tale ", "beans ", "eel and a hare "], start=1)]
    for k in (20, 60, 100):
        ranked = hybrid_retrieval.hybrid_retrieval({"raw_query": "coffee beans", "evidence": evidence}, embedding_model=Model(), k=k)["ranked_evidence"]
        assert ablations.RANKINGS[f"hybrid k={k}"](list(reversed(ranked))) == ranked


def test_rank_scores_count_only_facts_that_some_page_states():
    scores = ablations.rank_scores([1, 4, 11, None])
    assert (scores["facts ranked"], scores["top 3"], scores["top 5"], scores["top 10"]) == (3, 1 / 3, 2 / 3, 2 / 3)
    assert scores["mean 1/rank"] == pytest.approx((1 + 1 / 4 + 1 / 11) / 3)
    assert ablations.rank_scores([None])["top 3"] is None


def test_a_fact_must_be_in_one_line_of_a_page():
    fact = bench.Fact(id="F1", text="", match=[["Spain"], ["3.2%"]], sources=["https://x.com"], basis="page")
    split = _page("split", 1, 1, "Spain grew.\nItaly grew 3.2%.")
    whole = _page("whole", 2, 2, "Spain grew 3.2%.")
    assert ablations.first_rank(fact, [split, whole]) == 2
    assert ablations.first_rank(fact, [split]) is None


# --- The loop ---

def _saved_state():
    """Return a two-round run as the evaluation saves it, read back from JSON."""
    run, state = load_run(PC_SECOND), replay_run(PC_SECOND)
    first = sorted((item for item in state["evidence_store"] if item.batch_index == 0), key=lambda item: int(item.id[1:]))
    ranked = [{**_page("x", n, n, item.content), "source_url": item.url, "title": item.title, "rank": n,
               "sub_query": item.matched_sub_queries[0]} for n, item in enumerate(first, start=1)]
    state = {**state, "raw_query": run["raw_query"], "difficulty": "deep", "language": "en", "ranked_evidence": ranked, "evidence": ranked}
    state["evidence_store"] = [item.model_copy(update={"normalized_url": normalize_url(item.url)})
                               for item in state["evidence_store"]]
    return state


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setattr(synthesis_config, "SYNTHESIS_TEMPLATE_ONLY", True)
    state = _saved_state()
    state["final_answer"] = synthesize(state)
    monkeypatch.setattr(synthesis_config, "SYNTHESIS_TEMPLATE_ONLY", False)
    live._save(tmp_path / "answers" / "dev-09.json", {
        "benchmark_version": BENCHMARK.version, "record": record_from_state("dev-09", state), "facts": [], "template_final": None, "state": state})
    return json.loads((tmp_path / "answers" / "dev-09.json").read_text(encoding="utf-8"))["state"], tmp_path


def _no_calls(monkeypatch):
    def fail(*_, **__):
        raise AssertionError("a model was used")
    monkeypatch.setattr(hybrid_retrieval, "get_embedding_model", fail)
    monkeypatch.setattr("research_agent.nodes.synthesis.make_synthesis_llm", fail)


def test_the_first_round_uses_nothing_from_the_second(saved, monkeypatch):
    _no_calls(monkeypatch)
    state = ablations.load_state(saved[0])
    assert max(state["reports_by_round"]) == 1
    first = ablations.first_round(state)
    assert {item.batch_index for item in first["evidence_store"]} == {0}
    assert list(first["reports_by_round"]) == [0] and first["refinement_history"] == []
    assert first["verification_report"].claims == state["reports_by_round"][0].claims
    assert set(ablations.template_version(first).citations) <= {item.id for item in first["evidence_store"]}


def test_text_that_the_second_round_added_to_an_old_page_is_not_used(saved):
    state = ablations.load_state(saved[0])
    old = next(item for item in state["evidence_store"] if item.batch_index == 0)
    old.content = f"ROUND TWO TEXT [...] {old.content}"
    assert not any("ROUND TWO TEXT" in item.content for item in ablations.first_round(state)["evidence_store"])


def test_both_sides_count_their_issues_by_the_same_rules(saved):
    """A run saved by older code must not get a better or worse loop from a change of the rules."""
    state = ablations.load_state(saved[0])
    expected = len(ablations.loop_sides(state)[1]["unresolved_issues"])
    state["unresolved_issues"] = []
    assert len(ablations.loop_sides(state)[1]["unresolved_issues"]) == expected > 0


def test_a_complete_run_lacks_nothing(saved):
    assert ablations.missing(ablations.load_state(saved[0])) == []


@pytest.mark.parametrize("spoil, reason", [
    (lambda s: s["reports_by_round"].pop("0"), "first-round report"),
    (lambda s: s["reports_by_round"].pop("1"), "second-round report"),
    (lambda s: s.update(ranked_evidence=[]), "no ranked pages"),
    (lambda s: s["ranked_evidence"][0].pop("bm25_rank"), "no BM25 or semantic rank"),
    (lambda s: s["ranked_evidence"].reverse() or [p.update(rank=n) for n, p in enumerate(s["ranked_evidence"], 1)], "saved order"),
    (lambda s: s["evidence_store"].pop(0), "first-round pages"),
])
def test_a_run_that_lacks_something_is_named_and_not_used(saved, capsys, monkeypatch, spoil, reason):
    state, folder = saved
    path = folder / "answers" / "dev-09.json"
    whole = json.loads(path.read_text(encoding="utf-8"))
    spoil(whole["state"])
    path.write_text(json.dumps(whole), encoding="utf-8")
    monkeypatch.setattr(bench, "verified_facts", lambda _: {fact.id for query in BENCHMARK.queries for fact in query.facts})
    assert ablations.main(["--split", "dev", "--output", str(folder)]) == 1
    report = (folder / "ablations_dev.md").read_text(encoding="utf-8")
    assert "dev-09" in capsys.readouterr().out and reason in report
    assert "| dev-09 |" not in report


def test_the_report_makes_no_call_and_changes_no_saved_file(saved, monkeypatch):
    _no_calls(monkeypatch)
    monkeypatch.setattr(bench, "verified_facts", lambda _: {fact.id for query in BENCHMARK.queries for fact in query.facts})
    before = (saved[1] / "answers" / "dev-09.json").read_bytes()
    assert ablations.main(["--split", "dev", "--output", str(saved[1])]) == 0
    report = (saved[1] / "ablations_dev.md").read_text(encoding="utf-8")
    assert all(f"| {mode} |" in report for mode in ablations.RANKINGS) and "| dev-09 |" in report
    assert (saved[1] / "answers" / "dev-09.json").read_bytes() == before


def test_unticked_facts_stop_the_ablation(saved, monkeypatch, capsys):
    monkeypatch.setattr(bench, "verified_facts", lambda _: set())
    assert ablations.main(["--split", "dev", "--output", str(saved[1])]) == 1
    assert "not ticked" in capsys.readouterr().out


def test_output_inside_the_repository_is_refused(capsys):
    assert ablations.main(["--split", "dev", "--output", str(live.REPO_ROOT / "x")]) == 1
    assert "outside the repository" in capsys.readouterr().out
