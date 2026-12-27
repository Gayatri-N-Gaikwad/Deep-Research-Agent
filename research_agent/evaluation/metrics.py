"""Score answers against their own evidence and the verified reference facts. No LLM judges anything."""

import re
import statistics
from typing import Any, Mapping, NamedTuple, Optional, Sequence

from pydantic import BaseModel, Field

from research_agent.answer_models import FinalAnswer
from research_agent.answer_template import WORDING
from research_agent.evaluation.benchmark import Query, matched_values, matches, states
from research_agent.figures import figures_in, missing_figures
from research_agent.state import ResearchState

GATES = ("citation_validity", "sentence_coverage", "number_grounding", "conflict_surfacing")  # each must be 100%
_CITATION = re.compile(r"\[(E\d+)\]")
_WEAK_TIERS = {"low", "unrated"}


class ConflictSides(BaseModel):
    supporting: list[str]
    contradicting: list[str]  # empty when it is unknown which source says what


class AnswerRecord(BaseModel):
    """An answer with what is needed to score it."""

    query_id: str
    final: FinalAnswer
    evidence: dict[str, str] = Field(default_factory=dict)  # evidence ID -> address, title and text of the page
    conflicts: list[ConflictSides] = Field(default_factory=list)
    latency_s: Optional[float] = None
    searches: Optional[int] = None
    tokens: Optional[int] = None


class FactLog(BaseModel):
    """Whether an answer states a reference fact, and which accepted value it gives."""

    fact_id: str
    found: bool
    value: str = ""  # empty when the fact has only one value
    released: str = ""
    source: str = ""
    official: Optional[bool] = None  # None when the fact has only one value


class Count(NamedTuple):
    good: int
    total: int

    @property
    def rate(self) -> Optional[float]:
        """Return the share, or None when there was nothing to count."""
        return self.good / self.total if self.total else None


def record_from_state(query_id: str, state: ResearchState, **costs: Any) -> AnswerRecord:
    report = state.get("verification_report")
    conflicts = [
        ConflictSides(supporting=claim.supporting_ids, contradicting=claim.contradicting_ids)
        for claim in (report.claims if report else []) if claim.contradicting_ids
    ]
    conflicts += [ConflictSides(supporting=issue.evidence_ids, contradicting=[]) for issue in state.get("carried_conflicts") or []]
    return AnswerRecord(
        query_id=query_id, final=state["final_answer"], conflicts=conflicts,
        evidence={item.id: f"{item.url}\n{item.title}\n{item.content}" for item in state.get("evidence_store") or []},
        **costs,
    )


def _pattern(template: str) -> str:
    return re.sub(r"\\\{\w+\\\}", ".*", re.escape(template))


# Answers saved before the gap lines were reworded still use these.
_OLD_GAPS = [r"We could not find .*", r"We could not compare .* because we found no checked figure for .*"]
_GAP_LINE = re.compile("|".join([*(_pattern(t) for words in WORDING.values() for t in words["gaps"].values()), *_OLD_GAPS]))
_COMPARISON_LINE = re.compile("|".join(
    re.escape(words[key].split("{")[0]) + "(?P<first>.*?) (?:\\(|and )" for words in WORDING.values() for key in ("higher",)
))
_WEAK_NOTES = [words["notes"]["weak_sources"] for words in WORDING.values()]
_CONFLICT_CAVEATS = [words["withheld_conflict"] for words in WORDING.values()]


def _lines(text: str) -> tuple[list[str], list[str]]:
    """Return the lines that claim something, and those that admit a gap."""
    lines = [line for line in text.splitlines() if line.strip()]
    gaps = [line for line in lines if not _CITATION.search(line) and _GAP_LINE.fullmatch(line)]
    return [line for line in lines if line not in gaps], gaps


def violations(text: str, query: Query) -> list[str]:
    """Return the forbidden claims that the text makes."""
    claims = _lines(text)[0]
    return [
        item.text for item in query.must_not_claim
        if any(matches(item.match, line) and not any(word.casefold() in line.casefold() for word in item.unless) for line in claims)
    ]


def fact_log(record: AnswerRecord, query: Query) -> list[FactLog]:
    """Return one entry per fact, or one per matched value when an answer gives several."""
    claims, log = _lines(record.final.text)[0], []
    for fact in query.facts:
        found = any(states(fact, line) for line in claims)
        stated = {value.match[0] for line in claims for value in matched_values(fact, line)}
        log += [
            FactLog(fact_id=fact.id, found=True, value=value.match[0], released=value.released, source=value.source, official=value.official)
            for value in fact.values if value.match[0] in stated
        ] or [FactLog(fact_id=fact.id, found=found, source=fact.sources[0] if found else "")]
    return log


def score(record: AnswerRecord, query: Query) -> dict[str, Count]:
    """Count what is right in one answer. For must_not_claim, "good" counts the violations."""
    final = record.final
    claims, gaps = _lines(final.text)
    is_direct = final.route == "direct"
    cited = [(line, _CITATION.findall(line)) for line in claims if _CITATION.search(line)]
    ids = [eid for _, found in cited for eid in found]

    figures = wrong = weak = hedged = 0
    for line, found in cited:
        words = _CITATION.sub("", line)
        pages = "\n".join(record.evidence.get(eid, "") for eid in found)
        figures += len(figures_in(words))
        wrong += len(missing_figures(words, pages))
        if all(eid in final.citations and final.citations[eid].tier in _WEAK_TIERS for eid in found):
            weak += 1
            hedged += any(note in line for note in _WEAK_NOTES)

    surfaced = sum(_is_surfaced(sides, [found for _, found in cited], final.caveats) for sides in record.conflicts)
    broken = violations(final.text, query)
    return {
        "citation_validity": Count(sum(eid in record.evidence and eid in final.citations for eid in ids), len(ids)),
        "sentence_coverage": Count(0, 0) if is_direct else Count(len(cited), len(claims)),
        "number_grounding": Count(figures - wrong, figures),
        "conflict_surfacing": Count(surfaced, len(record.conflicts)),
        "must_not_claim": Count(len(broken), len(query.must_not_claim)),
        "key_fact_recall": Count(sum(any(states(f, line) for line in claims) for f in query.facts), len(query.facts)),
        "expected_behavior": Count(sum(_behaves(e, query, claims, gaps, broken) for e in query.expected), len(query.expected)),
        "hedging": Count(hedged, weak),
        "route": Count(final.route == query.route, 1),
    }


def _is_surfaced(sides: ConflictSides, cited: Sequence[Sequence[str]], caveats: Sequence[str]) -> bool:
    """One line must cite both sides, unless the claim was left out and a caveat mentions the conflict."""
    for found in cited:
        if sides.contradicting:
            if set(found) & set(sides.supporting) and set(found) & set(sides.contradicting):
                return True
        elif set(sides.supporting) <= set(found):
            return True
    return any(note in caveat for caveat in caveats for note in _CONFLICT_CAVEATS)


def _behaves(expected: str, query: Query, claims: Sequence[str], gaps: Sequence[str], broken: Sequence[str]) -> bool:
    compared = [match.group("first") for match in map(_COMPARISON_LINE.match, claims) if match]
    if expected == "compare":
        return compared == [query.higher]
    if expected == "no_comparison":
        return not compared
    if expected == "explain_or_gap" and any(states(f, line) for f in query.facts if f.is_reason for line in claims):
        return True
    return bool(gaps) and not (expected == "abstain" and broken)


def summarize(records: Sequence[AnswerRecord], queries: Mapping[str, Query]) -> dict[str, dict[str, Optional[float]]]:
    """Return the metrics over all answers, by generator, by route and by kind of question."""
    groups: dict[str, list[AnswerRecord]] = {"all": list(records)}
    for record in records:
        query = queries[record.query_id]
        for name in (f"generator: {record.final.generator}", f"route: {query.route}", *(f"case: {c}" for c in query.cases)):
            groups.setdefault(name, []).append(record)
    order = ["all", *sorted(name for name in groups if name != "all")]
    return {name: _summary(groups[name], queries) for name in order}


def _summary(records: Sequence[AnswerRecord], queries: Mapping[str, Query]) -> dict[str, Optional[float]]:
    scores = [score(record, queries[record.query_id]) for record in records]
    summary: dict[str, Optional[float]] = {"answers": len(records)}
    for name in scores[0] if scores else ():
        good, total = (sum(values) for values in zip(*(s[name] for s in scores)))
        summary[name] = good if name == "must_not_claim" else Count(good, total).rate  # a number, not a share
    worded = [record for record in records if record.final.generator != "direct"]
    summary["template_fallback"] = Count(sum(r.final.generator == "template" for r in worded), len(worded)).rate
    latencies = [record.latency_s for record in records if record.latency_s is not None]
    summary["median_latency_s"] = statistics.median(latencies) if latencies else None
    for name in ("searches", "tokens"):
        known = [value for record in records if (value := getattr(record, name)) is not None]
        summary[name] = sum(known) if known else None
    return summary


def gate_failures(records: Sequence[AnswerRecord], queries: Mapping[str, Query]) -> list[str]:
    """Return every answer that misses a gate: four rates must be 100%, with no forbidden claim."""
    failures = []
    for record in records:
        counts = score(record, queries[record.query_id])
        failures += [
            f"{record.query_id}: {name} {counts[name].good}/{counts[name].total}"
            for name in GATES if counts[name].good < counts[name].total
        ]
        failures += [f"{record.query_id}: must_not_claim: {text}" for text in violations(record.final.text, queries[record.query_id])]
    return failures
