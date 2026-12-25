# Deep Research Agent: project rules
- LangGraph research agent. Stages 1-7 done. Plan, wait for my approval, then edit.
- NEVER run main.py or any live API call (Groq, Gemini, NVIDIA, Tavily). Mocked tests only.
- Do not edit research_agent/nodes/llm_providers.py. Do not edit cross_verification.py unless
  the task says so.
- Every new state field goes into create_initial_state, the state-key tests and the REPL
  isolation tests.
- No silent defaults: fail loudly or stop with a named stop_reason.
- All existing tests must keep passing. Run the offline suite after every change:
  `python -m pytest` (pytest.ini deselects integration tests by default; the explicit form is
  `python -m pytest -m "not integration"`). `-m integration` makes live API calls: never run it.
- Report files changed and why. Keep code small and readable.
- Change of instructions: do NOT run git commit, git add, git reset or git push from now on. Leave
  all changes uncommitted; I will commit after Stage 7 is complete.
- Stages 1-7 are complete and pushed. Stage 8 (synthesis, citations, evaluation) is in progress on feature/stage8-synthesis.