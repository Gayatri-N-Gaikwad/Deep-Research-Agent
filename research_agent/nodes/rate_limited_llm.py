"""Ask the synthesis providers for a draft: Groq, then Gemini, then give up.

The verifier's own rate-limit class handles only its own schema and has one fallback, so this
is a separate, smaller one.
"""

import logging
import time
from typing import Any, Callable, Optional

from openai import LengthFinishReasonError
from pydantic import BaseModel

from research_agent import synthesis_config
from research_agent.answer_models import AnswerDraft
from research_agent.nodes.cross_verification import _is_rate_limit_error, _retry_after_seconds, _truncate_error_text
from research_agent.nodes.llm_providers import get_llm_for_provider

logger = logging.getLogger(__name__)

_LENGTH_FINISH_REASONS = {"length", "max_tokens"}  # Groq and Gemini, in lower case


class TruncatedResponseError(RuntimeError):
    """The provider stopped at the output limit, so its draft is incomplete."""


def make_synthesis_llm(provider: str, schema: type[BaseModel] = AnswerDraft) -> Any:
    """Build a client that makes one request per invoke. Gemini counts attempts, Groq retries."""
    settings: dict[str, Any] = (
        {"max_retries": 0, "reasoning_effort": synthesis_config.SYNTHESIS_REASONING_EFFORT}
        if provider == "groq" else {"max_retries": 1}
    )
    llm = get_llm_for_provider(
        provider,
        timeout=synthesis_config.SYNTHESIS_TIMEOUT_S,
        max_tokens=synthesis_config.SYNTHESIS_MAX_TOKENS,
        **settings,
    )
    return llm.with_structured_output(schema, include_raw=True)


class SynthesisLLM:
    """Serves one answer: a provider that failed is not tried again for its retry."""

    def __init__(self, make_llm: Callable[[str], Any] = make_synthesis_llm):
        self._make_llm = make_llm
        self._providers = list(synthesis_config.SYNTHESIS_PROVIDERS)
        self._waits_left = synthesis_config.SYNTHESIS_RATE_LIMIT_RETRIES
        self.token_count: Optional[int] = None  # of all calls that reported their usage

    def draft(self, messages: list[dict[str, str]]) -> Optional[tuple[Any, str]]:
        """Return a parsed draft and its provider, or None when every provider has failed."""
        while self._providers:
            provider = self._providers[0]
            try:
                return self._call(provider, messages), provider
            except TruncatedResponseError as exc:
                logger.error("synthesis response truncated: provider=%s, %s", provider, exc)
            except Exception as exc:
                if _is_rate_limit_error(exc) and self._wait(provider, exc):
                    continue
                logger.warning(
                    "synthesis provider %s failed: %s: %s", provider, type(exc).__name__, _truncate_error_text(exc)
                )
            self._providers.pop(0)
        return None

    def _call(self, provider: str, messages: list[dict[str, str]]) -> Any:
        limit = f"output limit={synthesis_config.SYNTHESIS_MAX_TOKENS} tokens"
        try:
            response = self._make_llm(provider).invoke(messages)
        except Exception as exc:
            if isinstance(exc, LengthFinishReasonError) or "max completion tokens" in str(exc).lower():
                raise TruncatedResponseError(limit) from exc
            raise
        raw = response["raw"]
        if raw.usage_metadata:
            self.token_count = (self.token_count or 0) + raw.usage_metadata["total_tokens"]
        if str(raw.response_metadata.get("finish_reason", "")).lower() in _LENGTH_FINISH_REASONS:
            raise TruncatedResponseError(limit)
        if response["parsed"] is None:
            raise ValueError(f"unparsable response: {response['parsing_error']}")
        return response["parsed"]

    def _wait(self, provider: str, exc: Exception) -> bool:
        """Sleep for the provider's retry-after; return False when waiting is not worthwhile."""
        cap = synthesis_config.SYNTHESIS_RATE_LIMIT_MAX_WAIT_S
        retry_after = _retry_after_seconds(exc)
        wait_s = cap if retry_after is None else retry_after
        if wait_s > cap or self._waits_left <= 0:
            return False
        self._waits_left -= 1
        logger.warning("synthesis rate-limited: provider=%s, waiting %.1fs", provider, wait_s)
        time.sleep(wait_s)
        return True
