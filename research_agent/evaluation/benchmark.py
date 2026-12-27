"""The benchmark questions, and the checklist in which a person verifies their reference facts.

A fact counts only after its box in reference_checklist.md is ticked. Nothing else can verify it.

    python -m research_agent.evaluation.benchmark    # rewrite the checklist, keeping ticks and notes
"""

from pathlib import Path
import re
from typing import Collection, Iterable, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from research_agent.figures import figures_in, missing_figures
from research_agent.indic_text import fold

FOLDER = Path(__file__).parent
BENCHMARK_PATH = FOLDER / "benchmark_v1.json"
CHECKLIST_PATH = FOLDER / "reference_checklist.md"

Groups = list[list[str]]  # one alternative of every group must be in the same line ("ship*": any ending; "re:": a pattern)
Case = Literal[
    "comparison", "metric_mismatch", "year_mismatch", "why", "vendor_table", "contradictory", "thin", "highest",
]
# compare: the comparison line names the right side first. no_comparison: no such line at all.
# explain_or_gap: a verified reason, or a line that admits the gap. abstain: a line that admits the gap.
Expected = Literal["compare", "no_comparison", "explain_or_gap", "abstain"]

# Subjects that shaped the prompts, rules or saved runs. No test question may be about them.
_DEVELOPMENT_TOPICS = re.compile(
    r"\bEVs?\b|\belectric (?:vehicle|car)s?\b|\bBYD\b|\bTesla\b|\bRho Motion\b|\bsmart ?phones?\b|\bPCs?\b|\brepo rate\b"
    r"|\bUPI\b|\blithium\b|\bElena Vance\b|\b15\s?% of\b", re.IGNORECASE,
)
_SMALL_WORDS = set("a an the of in on for to and or by is are was were do does did what which who when how many much as from with".split())
_SAME_QUERY = 0.6  # share of common words from which two questions count as the same


class UnverifiedFactsError(RuntimeError):
    """A question was about to be used although nobody has ticked its reference facts."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Value(_Strict):
    """One accepted value of a figure that was published more than once or by more than one body."""

    match: list[str]  # the value first, then its rounded forms
    released: str = Field(pattern=r"^\d{4}-\d\d-\d\d$")
    source: str = Field(pattern=r"^https://")
    official: bool  # False: only a news report states it, which the checklist marks
    note: str = ""


class Fact(_Strict):
    id: str
    text: str
    match: Groups
    sources: list[str] = Field(default_factory=list)  # URLs, or "calculation"
    values: list[Value] = Field(default_factory=list)  # one of them must be in the line too
    basis: Literal["page", "search result", "calculation", "memory"]  # what the draft rests on
    is_reason: bool = False
    note: str = ""

    @model_validator(mode="after")
    def _has_one_kind_of_source(self) -> "Fact":
        if bool(self.sources) == bool(self.values):
            raise ValueError(f"{self.id}: give either sources, or values with a source each")
        return self


class Forbidden(_Strict):
    """A claim the answer must not make. It is allowed in a line that also has an ``unless`` word."""

    text: str
    match: Groups
    why: str
    unless: list[str] = Field(default_factory=list)


class Query(_Strict):
    id: str
    split: Literal["dev", "test"]
    route: Literal["direct", "shallow", "deep"]
    query: str
    earlier: list[str] = Field(default_factory=list)  # wordings of saved runs, replaced because they were ambiguous
    cases: list[Case] = Field(default_factory=list)
    expected: list[Expected] = Field(default_factory=list)
    higher: str = ""
    facts: list[Fact] = Field(default_factory=list)
    must_not_claim: list[Forbidden] = Field(default_factory=list)
    note: str = ""

    @model_validator(mode="after")
    def _is_complete(self) -> "Query":
        if not self.facts and "abstain" not in self.expected:
            raise ValueError(f"{self.id}: no reference fact")
        if ("compare" in self.expected) != bool(self.higher):
            raise ValueError(f"{self.id}: 'compare' and 'higher' belong together")
        return self


class Benchmark(_Strict):
    version: str
    queries: list[Query]

    @model_validator(mode="after")
    def _ids_are_unique(self) -> "Benchmark":
        ids = [query.id for query in self.queries]
        texts: dict[str, Fact] = {}
        for fact in (fact for query in self.queries for fact in query.facts):
            if texts.setdefault(fact.id, fact) != fact:  # two questions may share one fact
                raise ValueError(f"two different facts are called {fact.id}")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate query id")
        return self


def load_benchmark() -> Benchmark:
    return Benchmark.model_validate_json(BENCHMARK_PATH.read_text(encoding="utf-8"))


# --- Matching ---

def matches(groups: Groups, line: str) -> bool:
    """Return True when the line has at least one alternative of every group."""
    return all(any(_has(alternative, line) for alternative in group) for group in groups)


def matched_values(fact: Fact, line: str) -> list[Value]:
    """Return the accepted values that the line gives for the fact, for a fact that has several."""
    return [value for value in fact.values if matches([*fact.match, value.match], line)]


def states(fact: Fact, line: str) -> bool:
    """Return True when the line states the fact."""
    return bool(matched_values(fact, line)) if fact.values else matches(fact.match, line)


def _has(wanted: str, line: str) -> bool:
    text = fold(line)
    if wanted.startswith("re:"):
        return re.search(wanted[3:], text, re.IGNORECASE) is not None
    word, end = (wanted[:-1], "") if wanted.endswith("*") else (wanted, r"(?!\w|[.,]\d)")
    if re.search(rf"(?<![\w.,]){re.escape(fold(word))}{end}", text, re.IGNORECASE):
        return True
    is_figure = re.fullmatch(r"[\d.,]+\s*(?:%|million|billion)?", wanted) and figures_in(wanted)
    return bool(is_figure) and not missing_figures(wanted, text)


# --- Development and test questions ---

def leaks(benchmark: Benchmark, used_queries: Iterable[str]) -> list[str]:
    """Return the test questions that development has already used, or that share one of its subjects."""
    used = [(text, _words(text)) for text in used_queries]
    found = []
    for query in (q for q in benchmark.queries if q.split == "test"):
        words = _words(query.query)
        if _DEVELOPMENT_TOPICS.search(query.query):
            found.append(f"{query.id}: a subject used in development")
        found += [
            f"{query.id}: like {text!r}" for text, others in used
            if words and others and len(words & others) / len(words | others) >= _SAME_QUERY
        ]
    return found


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", fold(text).casefold())) - _SMALL_WORDS


# --- Checklist ---

_HEADER = """# Reference facts to check

Claude drafted these facts. **None of them counts until you tick it.**

For each fact:
1. Open the source and find the statement. Compare the figure, its year, its unit and what it measures.
2. If it is right, change `[ ]` to `[x]`.
3. If it is wrong or you cannot find it, leave the box empty and write why after "Note:".

Change nothing else in a fact. If its text, "Look for" or source changes, its tick is refused.

"Look for" is what one line of an answer must contain to count: one choice from every part ("ship*" is any ending).
With several sources, the first is the original publisher.

Some facts have more than one "Value", for example because the figure was revised. Each has the date of its
release and its own source. Check every one: your tick covers them all. **NOT OFFICIAL** means that I found
only a news report for that value. If you do not want to accept a value, say so after "Note:" and do not tick.

"Drafted from" tells you how closely to look:
- **page**: a script or Claude found it on the first source page.
- **search result**: seen only in a search summary; the page did not open for a script. Look closely.
- **memory**: well-known, but not looked up. Look closely.
- **calculation**: check it with a calculator.

"Must not say" and "Expected" are not facts to tick, but tell Claude if one looks wrong.
"""


def render_checklist(benchmark: Benchmark, ticked: Collection[str] = (), notes: Optional[dict[str, str]] = None) -> str:
    """Return the checklist. A fact that two questions share is listed under the first one."""
    notes = notes or {}
    lines, listed = [_HEADER], set()
    for query in benchmark.queries:
        lines.append(f"\n## {query.id} ({query.route}): {query.query}\n")
        if query.note:
            lines.append(f"{query.note}\n")
        for fact in query.facts:
            if fact.id in listed:
                lines.append(f"Also uses {fact.id}, listed above.\n")
                continue
            listed.add(fact.id)
            lines += [*_fact_lines(fact, fact.id in ticked), f"  - Note:{notes.get(fact.id, '')}", ""]
        if not query.facts:
            lines.append("No fact to check: the right answer admits that nothing reliable was found.\n")
        lines += [f"Must not say: {item.text}. {item.why}\n" for item in query.must_not_claim]
        if query.expected:
            lines.append(f"Expected: {', '.join(e.replace('_', ' ') for e in query.expected)}"
                         f"{f' ({query.higher} is higher)' if query.higher else ''}\n")
    return "\n".join(lines).rstrip() + "\n"


def _fact_lines(fact: Fact, is_ticked: bool) -> list[str]:
    looked_for = " + ".join(" or ".join(a for a in group if not a.startswith("re:")) or "the statement" for group in fact.match)
    looked_for += " + one of these values" if fact.values else ""
    return [
        f"- [{'x' if is_ticked else ' '}] {fact.id}: {fact.text}",
        f"  - Look for: {looked_for}",
        *(f"  - Source: {source}" for source in fact.sources),
        *(
            f"  - Value: {' or '.join(value.match)}, released {value.released}{'' if value.official else ', **NOT OFFICIAL**'}: "
            f"{value.source}{f' ({value.note})' if value.note else ''}" for value in fact.values
        ),
        f"  - Drafted from: {fact.basis}{f'. {fact.note}' if fact.note else ''}",
    ]


def updated_checklist(benchmark: Benchmark, checklist: str) -> str:
    """Return the checklist for the current benchmark, with the ticks and notes of the old one."""
    notes, fact_id = {}, ""
    for line in checklist.splitlines():
        if found := re.match(r"- \[[ xX]\] (F\d+): ", line):
            fact_id = found.group(1)
        elif line.startswith("  - Note:"):
            notes[fact_id] = line.removeprefix("  - Note:").rstrip()
    return render_checklist(benchmark, verified_facts(benchmark, checklist), notes)


def verified_facts(benchmark: Benchmark, checklist: Optional[str] = None) -> set[str]:
    """Return the ticked facts. A tick on a fact that has changed since raises an error."""
    text = CHECKLIST_PATH.read_text(encoding="utf-8") if checklist is None else checklist
    lines = [line.rstrip() for line in text.splitlines()]
    ticked = set()
    for fact in {fact.id: fact for query in benchmark.queries for fact in query.facts}.values():
        rows = [n for n, line in enumerate(lines) if re.match(rf"- \[[ xX]\] {fact.id}: ", line)]
        if len(rows) != 1:
            raise ValueError(f"The checklist must list {fact.id} once, with [ ] or [x].")
        expected = _fact_lines(fact, True)
        found = lines[rows[0]:rows[0] + len(expected)]
        if found[0][3] in "xX":
            if [found[0].replace("[X]", "[x]"), *found[1:]] != expected:
                raise ValueError(f"{fact.id} is ticked, but its text or source differs from the benchmark. Check it again.")
            ticked.add(fact.id)
    return ticked


def require_verified(queries: Sequence[Query], verified: Collection[str]) -> None:
    missing = list(dict.fromkeys(fact.id for query in queries for fact in query.facts if fact.id not in verified))
    if missing:
        raise UnverifiedFactsError(f"{len(missing)} reference facts are not ticked in {CHECKLIST_PATH.name}: {', '.join(missing)}")


if __name__ == "__main__":
    current = load_benchmark()
    old = CHECKLIST_PATH.read_text(encoding="utf-8") if CHECKLIST_PATH.exists() else render_checklist(current)
    CHECKLIST_PATH.write_text(updated_checklist(current, old), encoding="utf-8")
    print(f"Wrote {CHECKLIST_PATH} with {len(verified_facts(current))} ticks.")
