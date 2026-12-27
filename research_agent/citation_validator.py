"""Check in code that an answer says only what its statement plan allows.

validate_draft checks the wording of each statement; validate_answer_text checks the citations
of the finished text. Both return the problems found, and an empty list means valid. The
checks need no English, except that names are recognised by their capital letters.
"""

import re
from typing import Collection

from research_agent.answer_models import AnswerDraft, Statement, StatementPlan
from research_agent.answer_template import cited_ids, comparison_texts, gap_lines, usable_statements
from research_agent.data_basis import split_sentences
from research_agent.direction_check import direction_errors
from research_agent.electric_wording import electric_kind
from research_agent.explanation_quotes import gives_reason_text, names_giving_reason
from research_agent.figures import missing_figures
from research_agent.indic_text import fold
from research_agent.organization_config import (
    ORGANIZATION_DOMAINS,
    attributed_organizations,
    is_own_site,
    text_names_organization,
    text_names_source,
)
from research_agent.year_scope import stated_years

_CITATION = re.compile(r"\[(E[0-9]+)\]")
_CITATION_LIKE = re.compile(r"[\[(]\s*E\s*\d+")
_WORD = re.compile(r"\w+")
_NAME = re.compile(r"(?<!\w)[A-Z]\w*")
_SENTENCE_START = re.compile(r"(?:^|[.!?:]\s|[\"'\u201c\u2018(])\s*$")


def validate_draft(draft: AnswerDraft, plan: StatementPlan) -> list[str]:
    """Return every way in which the draft differs from the plan."""
    return [f"{sid}: {error}" for sid, errors in errors_by_statement(draft, plan).items() for error in errors]


def errors_by_statement(draft: AnswerDraft, plan: StatementPlan) -> dict[str, list[str]]:
    """Return the problems of each statement ID that has any, unknown IDs included."""
    statements = {statement.id: statement for statement in usable_statements(plan)}
    known_names = set().union(*map(_names_inside, [*plan.questions, *(s.text for s in plan.statements)]))
    errors: dict[str, list[str]] = {}
    seen: list[str] = []
    for sentence in draft.sentences:
        statement = statements.get(sentence.statement_id)
        if statement is None:
            found = ["not a statement to word; remove it"]
        elif statement.id in seen:
            found = ["worded more than once"]
        else:
            found = _sentence_errors(sentence.text, statement, known_names)
        if found:
            errors.setdefault(sentence.statement_id, []).extend(found)
        seen.append(sentence.statement_id)
    errors.update({sid: ["missing; word every statement"] for sid in statements if sid not in seen})
    return errors


def _sentence_errors(text: str, statement: Statement, known_names: set[str]) -> list[str]:
    if not text.strip():
        return ["the text is empty"]
    if statement.label == "comparison":
        return [] if text in comparison_texts(statement) else ["code writes the comparison; remove it"]
    is_conflict = statement.label == "conflict"
    sources = [*statement.sources, *statement.opposing_sources]
    allowed = "\n".join([statement.text, *(statement.passages.values() if is_conflict else ())])
    errors: list[str] = []

    if _CITATION_LIKE.search(text):
        errors.append("remove the citation; code adds citations")
    if "\n" in text.strip() or (
        not is_conflict and _sentence_count(text) > max(1, _sentence_count(statement.text))
    ):
        errors.append("write exactly one sentence")

    # Digits and capitals inside a source's own name are not figures, years or new names.
    bare = _without_sources(text, sources)
    errors.extend(f"{figure} is not in the statement" for figure in missing_figures(bare, allowed))
    errors.extend(f"leaves out {figure}" for figure in missing_figures(statement.text, text))
    errors.extend(f"the year {y} is not in the statement" for y in sorted(stated_years(bare) - stated_years(allowed)))
    errors.extend(f"leaves out {y}" for y in sorted(stated_years(statement.text) - stated_years(text)))

    if not is_conflict and (electric_kind(text) == "battery") != (electric_kind(statement.text) == "battery"):
        errors.append("keep 'electric' exactly as specific as the statement has it, such as 'battery-electric'")

    opposing = "\n".join(statement.passages[eid] for eid in statement.contradicting_ids) if is_conflict else None
    errors.extend(direction_errors(bare, _without_sources(statement.text, sources), opposing))

    # A domain allows only itself: "iea-analytics.org" does not allow the name "IEA".
    names = " ".join(source for source in sources if "." not in source)
    allowed_words, words = _words(f"{allowed}\n{names}"), _words(text)
    new_names = [name for name in _names(bare, known_names) if not _has_name(name, allowed_words)]
    new_names += [
        name for name in attributed_organizations(bare)
        if name not in sources and not text_names_organization(allowed, name)
    ]
    errors.extend(f"{name} is not in the statement" for name in dict.fromkeys(new_names))
    errors.extend(
        f"leaves out {name}" for name in _names(statement.text, known_names) if not _has_name(name, words)
    )

    if gives_reason_text(statement.text):
        errors.extend(
            f"{name} did not give this reason; do not write that it says so" for name in names_giving_reason(text)
            if name not in names_giving_reason(statement.text)
            and not any(name.casefold() == source.casefold() or is_own_site(name, source) for source in sources)
        )

    if is_conflict and not statement.contradicting_ids:
        errors.extend(f"name the source {s}" for s in sources if not text_names_source(text, s))
    elif statement.label != "fact":
        for side in filter(None, (statement.sources, statement.opposing_sources if is_conflict else [])):
            # The organization's own page comes first in the plan; another site may not stand in for it.
            if side[0] in ORGANIZATION_DOMAINS or any(
                is_own_site(name, side[0]) for name in attributed_organizations(statement.text)
            ):
                side = side[:1]
            if not any(text_names_source(text, source) for source in side):
                errors.append(f"name the source, exactly as written: {' or '.join(side)}")
    return errors


def _sentence_count(text: str) -> int:
    return sum(bool(sentence.strip()) for sentence in split_sentences(text.strip()))


def _words(text: str) -> set[str]:
    return set(_WORD.findall(fold(text).casefold()))


def _has_name(name: str, words: set[str]) -> bool:
    """Look a name up among words; "EV" and "EVs" are the same name."""
    folded = name.casefold()
    return bool({folded, f"{folded}s", folded.removesuffix("s")} & words)


def _names_inside(text: str) -> set[str]:
    """Return capitalized words that do not merely start a sentence."""
    folded = fold(text)
    return {m.group(0) for m in _NAME.finditer(folded) if not _SENTENCE_START.search(folded[:m.start()])}


def _names(text: str, known_names: set[str]) -> list[str]:
    """Return the names in text; a word that starts a sentence counts only if known as a name."""
    inside = _names_inside(text)
    return list(dict.fromkeys(n for n in _NAME.findall(fold(text)) if n in inside or n in known_names))


def _without_sources(text: str, sources: list[str]) -> str:
    for source in sorted(sources, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(source)}(?!\w)", " ", text, flags=re.IGNORECASE)
    return text


def validate_answer_text(
    text: str,
    plan: StatementPlan,
    store_ids: Collection[str],
    language: str,
) -> list[str]:
    """Check the finished text line by line.

    Every line needs exactly its statement's citations, all in the store. The only lines
    without a citation are the plan's own gap lines, and none of those may be left out.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    cited = [line for line in lines if _CITATION.search(line)]
    uncited = [line for line in lines if not _CITATION.search(line)]
    statements = usable_statements(plan)
    errors: list[str] = []
    if len(cited) != len(statements):
        errors.append(f"{len(cited)} cited lines for {len(statements)} statements")
    for line, statement in zip(cited, statements):
        found, expected = _CITATION.findall(line), cited_ids(statement)
        if found != expected:
            errors.append(f"{statement.id}: cites {found}, expected {expected}")
    unknown = {eid for line in cited for eid in _CITATION.findall(line)} - set(store_ids)
    if unknown:
        errors.append(f"cited IDs that are not in the evidence store: {sorted(unknown)}")
    gaps = gap_lines(plan, language)
    errors.extend(f"line without a citation: {line!r}" for line in uncited if line not in gaps)
    errors.extend(f"gap left out: {line!r}" for line in gaps if line not in uncited)
    return errors
