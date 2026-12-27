"""Stage 8 synthesis for every route: plan, wording by an LLM, checks, and the final answer.

The LLM only words what the plan allows. A sentence that fails the checks twice is replaced by
its template sentence, and without any usable wording the whole answer is the template. The
shallow route plans from quoted passages, and the direct route only adds a label.
"""

from collections import Counter
from functools import partial
import json
import logging
import time
from typing import Any, Callable, Optional

from research_agent import synthesis_config
from research_agent.answer_models import AnswerDraft, AnswerSentence, Caveat, Citation, FinalAnswer, RejectedDraft, StatementPlan
from research_agent.answer_template import caveat_texts, cited_ids, direct_text, render_answer, template_draft, usable_statements
from research_agent.citation_validator import errors_by_statement, validate_answer_text, validate_draft
from research_agent.nodes.rate_limited_llm import SynthesisLLM, make_synthesis_llm
from research_agent.shallow_synthesis import ShallowDraft, shallow_plan
from research_agent.source_tiers import source_tier
from research_agent.state import ResearchState
from research_agent.statement_policy import build_statement_plan, decide_confidence
from research_agent.synthesis_prompt import build_synthesis_messages, estimate_prompt_tokens

logger = logging.getLogger(__name__)


class SynthesisError(RuntimeError):
    """Raised when even the template answer fails the checks."""


def synthesis_node(state: ResearchState) -> ResearchState:
    """Graph node: add the final answer and log how it was written."""
    started = time.perf_counter()
    answer = synthesize(state)
    logger.info(
        "synthesis completed in %.3fs: generator=%s, tokens=%s, confidence=%s, template_statements=%s",
        time.perf_counter() - started, answer.generator, answer.token_count, answer.confidence,
        answer.template_statements,
    )
    return {**state, "final_answer": answer}


def synthesize(state: ResearchState, make_llm: Optional[Callable[[str], Any]] = None) -> FinalAnswer:
    """Return the final answer of any route. Only the direct route's is not checked, and it says so."""
    if state["difficulty"] == "direct":
        return _direct_answer(state)
    if state["difficulty"] == "shallow":
        return _shallow_answer(state, make_llm or partial(make_synthesis_llm, schema=ShallowDraft))
    return _deep_answer(state, make_llm or make_synthesis_llm)


def _direct_answer(state: ResearchState) -> FinalAnswer:
    """Label the model's own answer. Nothing was checked, so its confidence is never "high"."""
    return FinalAnswer(
        text=direct_text(state["answer"], state["language"]), confidence="medium", route="direct",
        language=state["language"], generator="direct",
    )


def _shallow_answer(state: ResearchState, make_llm: Callable[[str], Any]) -> FinalAnswer:
    """Word the sentences that passed the page checks with the template, which adds their sources."""
    llm = SynthesisLLM(make_llm)
    plan, provider, rejected = shallow_plan(state, llm)
    language = state["language"]
    items = {item.id: item for item in state.get("evidence_store") or []}
    text, errors = _render(plan, {s.statement_id: s.text for s in template_draft(plan, language).sentences}, language, items)
    if errors:
        raise SynthesisError(f"The shallow answer failed the final check: {errors}")
    return FinalAnswer(
        text=text,
        citations=_citations(plan, items),
        confidence=decide_confidence(plan, "medium"),  # one search and no cross-check
        caveats=caveat_texts(plan, language),
        route="shallow" if state.get("direct_confidence") is None else "direct \u2192 shallow",
        language=language,
        generator=provider or "template",
        rejected_drafts=rejected,
        token_count=llm.token_count,
    )


def _deep_answer(state: ResearchState, make_llm: Callable[[str], Any]) -> FinalAnswer:
    plan = build_statement_plan(state)
    language = state["language"]
    items = {item.id: item for item in state.get("evidence_store") or []}
    template = {s.statement_id: s.text for s in template_draft(plan, language).sentences}
    comparisons = {s.id for s in plan.statements if s.label == "comparison"}
    llm = SynthesisLLM(make_llm)
    template_only = synthesis_config.SYNTHESIS_TEMPLATE_ONLY
    worded, rejected = _word(plan, language, llm) if template and not template_only else ({}, [])

    text, errors = _render(plan, {**template, **{sid: text for sid, (text, _) in worded.items()}}, language, items)
    if errors and worded:
        logger.error("synthesis answer failed the final check, using the template: %s", errors)
        rejected += [
            RejectedDraft(
                statement_id=sid, attempt=synthesis_config.SYNTHESIS_ATTEMPTS, provider=provider, text=wording,
                problems=[f"the whole answer failed the final check: {error}" for error in errors],
            )
            for sid, (wording, provider) in worded.items()
        ]
        worded = {}
        text, errors = _render(plan, template, language, items)
    if errors:
        raise SynthesisError(f"The template answer failed the final check: {errors}")

    if template and not worded and not template_only:
        plan = plan.model_copy(update={"caveats": [*plan.caveats, Caveat(code="llm_not_used")]})
    providers = Counter(provider for _, provider in worded.values())
    return FinalAnswer(
        text=text,
        citations=_citations(plan, items),
        confidence=decide_confidence(plan, state["verification_report"].overall_reliability),
        caveats=caveat_texts(plan, language),
        unresolved_issues=state.get("unresolved_issues") or [],
        route=state["difficulty"],
        language=language,
        generator=providers.most_common(1)[0][0] if providers else "template",
        template_statements=[sid for sid in template if sid not in worded and sid not in comparisons],
        rejected_drafts=rejected,
        token_count=llm.token_count,
    )


def _citations(plan: StatementPlan, items: dict[str, Any]) -> dict[str, Citation]:
    """Return every cited page by its evidence ID, in ID order."""
    cited = sorted({eid for s in usable_statements(plan) for eid in cited_ids(s)}, key=lambda eid: int(eid[1:]))
    return {
        eid: Citation(
            title=items[eid].title, url=items[eid].url,
            tier=source_tier(items[eid].url, items[eid].title, items[eid].content),
        )
        for eid in cited
    }


def _render(plan: StatementPlan, texts: dict[str, str], language: str, items: dict[str, Any]) -> tuple[str, list[str]]:
    """Return the finished answer and every problem the checks find in it."""
    draft = AnswerDraft(sentences=[AnswerSentence(statement_id=sid, text=text) for sid, text in texts.items()])
    text = render_answer(plan, draft, language)
    return text, [*validate_draft(draft, plan), *validate_answer_text(text, plan, set(items), language)]


def _word(plan: StatementPlan, language: str, llm: SynthesisLLM) -> tuple[dict[str, tuple[str, str]], list[RejectedDraft]]:
    """Return the accepted wording and its provider by statement ID, and every rejected wording.

    Rejected statements are retried.
    """
    accepted: dict[str, tuple[str, str]] = {}
    all_rejected: list[RejectedDraft] = []
    pending = {statement.id: statement for statement in usable_statements(plan) if statement.label != "comparison"}
    feedback: list[dict[str, str]] = []
    for attempt in range(1, synthesis_config.SYNTHESIS_ATTEMPTS + 1):
        messages = build_synthesis_messages(
            plan.model_copy(update={"statements": list(pending.values())}), language
        ) + feedback
        tokens = estimate_prompt_tokens(messages)
        if tokens > synthesis_config.SYNTHESIS_PROMPT_TOKEN_BUDGET:
            logger.error("synthesis prompt over budget: estimated_tokens=%d, budget=%d", tokens,
                         synthesis_config.SYNTHESIS_PROMPT_TOKEN_BUDGET)
            break
        result = llm.draft(messages)
        if result is None:
            break
        draft, provider = result
        errors = errors_by_statement(draft, plan)
        texts = {sentence.statement_id: sentence.text for sentence in draft.sentences}
        rejected = []
        for sid, statement in list(pending.items()):
            if sid not in errors:
                accepted[sid] = (texts[sid], provider)
                del pending[sid]
                continue
            rejected.append({"statement_id": sid, "text": texts.get(sid, ""), "problems": errors[sid]})
            all_rejected.append(RejectedDraft(
                statement_id=sid, attempt=attempt, provider=provider, text=texts.get(sid, ""), problems=errors[sid],
            ))
            logger.warning(
                "synthesis rejected %s (attempt %d, %s): %s | claim=%r | draft=%r",
                sid, attempt, provider, "; ".join(errors[sid]), statement.text, texts.get(sid, ""),
            )
        if not pending:
            break
        feedback = [{
            "role": "user",
            "content": "Your last wording of these statements was rejected. Word them again without the "
            f"listed problems:\n{json.dumps(rejected, ensure_ascii=False)}",
        }]
    return accepted, all_rejected
