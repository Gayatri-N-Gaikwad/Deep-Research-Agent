"""Configuration constants for Stage 8 synthesis."""

PASSAGE_MAX_CHARS: int = 300  # evidence shown per statement and source

SYNTHESIS_TEMPLATE_ONLY: bool = False  # True: never call an LLM; lets the benchmark compare both modes
SYNTHESIS_PROVIDERS: tuple[str, ...] = ("groq", "gemini")  # in this order; the template comes last
SYNTHESIS_ATTEMPTS: int = 2  # 1 initial draft + 1 retry of the rejected statements
SYNTHESIS_RATE_LIMIT_RETRIES: int = 1  # waits per answer
SYNTHESIS_RATE_LIMIT_MAX_WAIT_S: float = 20.0
SYNTHESIS_REASONING_EFFORT: str = "low"  # Groq only
SYNTHESIS_TIMEOUT_S: float = 45.0

# Together these stay below Groq's 8,000 tokens per minute. In the 2026-12-25 probe 11 statements took
# at most 1,171 output tokens, up to 640 of them Groq's reasoning, which counts towards the limit.
SYNTHESIS_MAX_TOKENS: int = 2500
SYNTHESIS_PROMPT_TOKEN_BUDGET: int = 3500
# Shallow route: this many pages and characters fit the prompt budget above.
SHALLOW_MAX_PAGES: int = 4
SHALLOW_PAGE_MAX_CHARS: int = 1500
SHALLOW_MAX_SENTENCES: int = 4
# Measured in that probe, response schema included: 3.1 (Groq) and 3.2 (Gemini). Not valid for Devanagari.
PROMPT_CHARS_PER_TOKEN: float = 3.0
