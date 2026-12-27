"""Offline tests for the live probe of the verifier's quote schema, using fake LLMs."""

import json

from langchain_core.messages import AIMessage
import pytest

from research_agent.evidence_models import Claim, Quote, VerificationReport
from scripts import probe_verifier_quotes as probe

USAGE = {"input_tokens": 5000, "output_tokens": 900, "total_tokens": 5900}
CASES = {case.name: case for case in probe.build_cases()}
CONTROL = CASES["control"]


def _report(quotes):
    return VerificationReport(
        claims=[Claim(
            claim="Totals differ because Rho Motion includes vans, while the IEA counts only cars.",
            sub_query=CONTROL.sub_queries[-1], supporting_ids=["E1", "E2"], status="single_source", note="",
            answer_type="explanation", quotes=quotes,
        )],
        overall_reliability="medium", summary="",
    )


GOOD = _report([
    Quote(evidence_id="E1", text="The IEA counts passenger cars only"),
    Quote(evidence_id="E2", text="Our totals include passenger cars and light-duty vans"),
    Quote(evidence_id="E2", text="Our total is higher than the IEA's because it also counts vans"),
])
METHODS_ONLY = _report(GOOD.claims[0].quotes[:2])
INVENTED = _report([Quote(evidence_id="E1", text="The IEA uses its own secret model for this")])


class FakeLLM:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), 0

    def invoke(self, messages):
        self.calls += 1
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        parsed = {"parsed": response, "parsing_error": None if response else ValueError("bad json")}
        return {"raw": AIMessage("{}", usage_metadata=USAGE), **parsed}


@pytest.fixture
def run(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(probe, "OUTPUT_DIR", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google-key")

    def start(*args, groq=(GOOD,) * 3, gemini=(GOOD,) * 3):
        llms, waits = {"groq": FakeLLM(groq), "gemini": FakeLLM(gemini)}, []
        monkeypatch.setattr(probe, "make_llm", llms.__getitem__)
        monkeypatch.setattr(probe.time, "sleep", waits.append)
        code = probe.main(list(args))
        return code, capsys.readouterr().out, [llm.calls for llm in llms.values()], waits

    return start


def test_without_the_flag_nothing_is_called(run, tmp_path):
    code, out, calls, waits = run("--save")
    assert code == 0 and "Planned live calls: 6" in out and "--confirm-live" in out
    assert "openai/gpt-oss-120b" in out and "gemini-3.5-flash-lite" in out
    assert calls == [0, 0] and waits == [] and not list(tmp_path.iterdir())


def test_with_the_flag_it_makes_exactly_the_planned_calls(run):
    code, out, calls, waits = run("--confirm-live")
    assert code == 0 and calls == [3, 3] and waits == [60, 60]
    assert "parsed 3/3" in out and "5900" in out and "latency" in out


def test_one_provider_can_be_probed_alone(run, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    code, out, calls, _ = run("--confirm-live", "--provider", "groq")
    assert code == 0 and "Planned live calls: 3" in out and calls == [3, 0]


def test_a_missing_key_stops_before_any_call(run, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    code, out, calls, _ = run("--confirm-live")
    assert code == 1 and "GOOGLE_API_KEY" in out and calls == [0, 0]


def test_the_pipelines_own_check_judges_the_quotes():
    assert probe.judge(GOOD, CONTROL)["reasons"] == [{"claim": GOOD.claims[0].claim, "quotes": [q.model_dump() for q in GOOD.claims[0].quotes], "kept": True}]
    assert probe.judge(INVENTED, CONTROL)["reasons"][0]["kept"] is False
    assert probe.judge(METHODS_ONLY, CONTROL)["reasons"][0]["kept"] is False  # no passage states a cause


def test_failures_are_reported_and_do_not_stop_the_other_calls(run):
    code, out, calls, _ = run("--confirm-live", groq=[RuntimeError("429 for org_01abcXYZ1234"), None, INVENTED])
    assert code == 0 and calls == [3, 3]
    assert "parsed 1/3" in out and "429 for" in out and "org_01abcXYZ1234" not in out
    assert "bad json" in out and "DROPPED" in out


def test_save_keeps_every_run_even_after_an_interruption(run, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run("--confirm-live", "--save", gemini=[KeyboardInterrupt()])
    (path,) = tmp_path.iterdir()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert len(saved["runs"]) == 1 and saved["runs"][0]["tokens"] == USAGE
    assert VerificationReport(**saved["runs"][0]["report"]) == GOOD


def test_the_two_live_cases_use_the_saved_pages_and_the_pipelines_prompt():
    assert set(CASES) == {"ev", "pc", "control"}
    system, user = probe.build_messages(CASES["ev"])[0]
    assert "17. `quotes`" in system["content"] and "[E15]" in user["content"]


@pytest.mark.parametrize(("provider", "attempts"), [("groq", 0), ("gemini", 1)])
def test_the_real_clients_accept_the_schema_and_cannot_retry(monkeypatch, provider, attempts):
    """Building a client makes no call."""
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    client = probe.make_llm(provider).first.steps__["raw"]  # the model with the schema bound to it
    assert "evidence_id" in str(client.kwargs)
    assert client.bound.max_retries == attempts
