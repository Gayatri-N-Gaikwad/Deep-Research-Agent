# Deep Research Agent 🚀

A robust, multi-stage agentic research pipeline built with **LangGraph** and an intelligent **multi-provider LLM abstraction layer**. The pipeline dynamically analyzes research queries, routes by difficulty, decomposes complex topics into parallel research tracks, and retrieves grounded evidence from the web.

---

## 🏗️ Architecture & Multi-Provider Strategy

Rather than relying on a single LLM provider and hitting restrictive free-tier rate limits, the pipeline distributes specialized tasks to candidate free-tier providers based on empirical speed, reliability, and structured output support:

```mermaid
flowchart TD
    User([User Query]) --> QU[Stage 1: Query Understanding\n⚡ Provider: Groq / openai/gpt-oss-120b]
    QU --> DR[Stage 2: Difficulty Router\n🧠 Provider: NVIDIA NIM / Nemotron 3.5 Lightning]
    DR -->|direct| DP[Stage 5: Direct Answer\n⚡ Provider: Groq / openai/gpt-oss-120b]
    DR -->|shallow| SP[Stage 5: Shallow Search\n🔎 Engine: Tavily / single track]
    DR -->|deep| PL[Stage 3: Planner & Decomposition\n🎯 Provider: Gemini / gemini-3.5-flash-lite]
    PL --> ST[Stage 4: Parallel Search Tracks\n🔎 Engine: Tavily Search API]
    DP -->|sure| SY
    DP -->|unsure| SP
    SP --> ES
    ST --> HR[Stage 5: Hybrid Retrieval\n⚖️ IndicSBERT + BM25Okapi]
    HR --> ES[Stage 6: Evidence Store\n🗂️ Stable evidence IDs]
    ES -->|shallow| SQ[Stage 8: Source Quality\n🧹 Best 4 pages]
    SQ --> SY
    ES -->|deep| CV[Stage 6: Cross-Verification\n⚡ Provider: Groq / openai/gpt-oss-120b]
    CV --> SC{Stage 7: Sufficiency Check}
    SC -->|gaps left| RL[Stage 7: Refinement Loop\n⚡ Groq + 🔎 Tavily]
    RL --> SC
    SC -->|stop| SY[Stage 8: Synthesis\n⚡ Groq, then Gemini, then template]
    RL -->|stop| SY
    SY --> Out([Result])
```

| Pipeline Node | Assigned Provider | Pinned Model | Role & Rationale |
|---|---|---|---|
| **Query Understanding** | **Groq** | `openai/gpt-oss-120b` | **Sub-second extraction (0.5s – 0.8s)** of intent, entities, and operational constraints. |
| **Difficulty Router** | **NVIDIA NIM** | `nvidia/nemotron-3.5-lightning-30b-a3b` | **Fast routing (1.0s – 2.5s)** into `shallow`, `direct`, or `deep` with reasoning control (`enable_thinking: False`). |
| **Planner & Decomposition** | **Gemini** | `gemini-3.5-flash-lite` | **Deep decomposition** into a research strategy with 2–3 independently searchable sub-queries. Gemini quota is preserved only for deep queries. |
| **Parallel Search Tracks** | **Tavily** | Search REST API | **Concurrent web search** and evidence collection across sub-queries. |
| **Direct Answer** | **Groq** | `openai/gpt-oss-120b` | **No-search answers** from model knowledge for `direct`-tier queries (e.g. math, general facts), labelled as not checked. Unless its confidence is high or medium, the query goes to Shallow Search. |
| **Shallow Search** | **Tavily** | Search REST API | **Single-track search** for `shallow`-tier queries; one Tavily call. Code keeps the best 4 pages, and every sentence must match a quoted passage. |
| **Hybrid Retrieval** | **Local (SBERT + BM25)** | `l3cube-pune/indic-sentence-bert-nli` | **Dual-signal ranking & RRF fusion (~176.6ms warm)** with exact URL deduplication across search tracks. |
| **Cross-Verification** | **Groq** | `openai/gpt-oss-120b` | **Checks claims against the evidence**, with Gemini as the fallback when rate-limited. |
| **Refinement Loop** | **Groq + Tavily** | `openai/gpt-oss-120b` | **Searches again** for gaps, conflicts and single-source claims (one round). |
| **Synthesis** | **Groq → Gemini → template** | `openai/gpt-oss-120b`, `gemini-3.5-flash-lite` | **Words the checked claims.** Code decides what may be said, adds the citations and rejects unsupported wording. |
| *Reserve Option 1* | *NVIDIA NIM Ultra* | `nvidia/nemotron-3-ultra-550b-a55b` | 550B frontier model with verified structured output support (~45s). |
| *Reserve Option 2* | *OpenRouter* | `nex-agi/nex-n2.5-mini:free` | Free-tier fallback aggregator. |

---

## 📦 Getting Started

  ### Prerequisites

  Before running the project, make sure you have:

  - Python 3.12.x (recommended: Python 3.12.2)
  - Git
  - API keys for Groq, NVIDIA, Google Gemini and Tavily.

  ### 1. Clone the Repository

  ```bash
    git clone https://github.com/Gayatri-N-Gaikwad/Deep-Research-Agent.git
    cd Deep-Research-Agent
  ```

  ### 2. Create and Activate Virtual Environment

  **Windows (PowerShell):**

  ```powershell
    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
  ```

  ### 3. Install Dependencies

  ```bash
    python -m pip install --upgrade pip
    pip install -r requirements.txt
  ```

  ### 4. Configure Environment Variables

  Copy the template `.env.example` to `.env`:

  ```powershell
    Copy-Item .env.example .env
  ```

  Add your API keys to the `.env` file.

  ### 5. Run the Project

  ```bash
  python main.py
  ```

### Example Queries
- **Deep Research Query (Full Pipeline):**
  ```text
  Compare the economic policies of the United States and Japan
  ```
- **Direct Query (No search required):**
  ```text
  What is 15 times 12?
  ```
- **Shallow Lookup Query (Single targeted search):**
  ```text
  What is the capital of France?
  ```

---

## 🧪 Testing

### Fast Offline Unit Tests (Mocked LLM, Zero API Quota)
Runs the full offline suite (900+ tests) covering state validation, graph routing, retrieval, cross-verification, the refinement loop, synthesis, and retry handling:
```bash
pytest -m "not integration" -v
```

### Live Integration Tests (Real API Calls)
Executes end-to-end node integration calls across Groq, NVIDIA NIM, and Gemini:
```bash
pytest -m integration -v --durations=0
```

---

## 📊 Evaluation

`research_agent/evaluation/benchmark_v1.json` holds 36 questions: 12 for tuning (dev) and 24 for one final run (test). No question or subject used in development may be in the test split; a test checks this.

1. **Check the facts.** Tick each correct fact in `research_agent/evaluation/reference_checklist.md`. Questions with an unticked fact are refused. An answer has recalled a fact only when one line has its figure, year, unit and metric; a right number without its year does not count. Where a figure was revised, the checklist gives the release date and source of every accepted value, and the report shows which one each answer matched.
2. **Run the dev questions** in batches. A later run continues where the last one stopped. Without `--confirm-live` it only prints the plan.
   ```bash
   python scripts/run_live_evaluation.py --split dev --output D:/evaluation --confirm-live --limit 4
   ```
3. **Write the report** and a sheet for grading up to 15 answers by hand. This makes no calls.
   ```bash
   python scripts/run_live_evaluation.py --split dev --output D:/evaluation --report
   ```
4. **Run the test split once**, after all tuning, with `--split test --tuning-finished`.

Four rates must be 100%: valid citations, every sentence cited, every figure found in its cited page, and every conflict shown. No answer may make a claim on its question's "must not say" list. The same gates run offline on the saved runs in the normal test command.

---

## 🔍 Structured-Output Compatibility Probe

A diagnostic CLI tool is included to test structured output across any candidate provider against all Pydantic schemas in the pipeline:
```bash
# Run probe across all active providers
python scripts/probe_structured_output.py

# Probe specific providers
python scripts/probe_structured_output.py --providers groq nvidia_nim

# Inspect validated Pydantic JSON payloads
python scripts/probe_structured_output.py --providers groq --show-payloads
```

---

## 📁 Repository Structure

```text
Deep-Research-Agent/
├── main.py                         # Top-level CLI entry point
├── pytest.ini                      # Pytest marker configuration
├── requirements.txt                # Pinned dependency versions
├── .env.example                    # Environment variable template
├── .gitignore                      # Safe Git exclusions (.env, caches, logs)
├── nodes/
│   └── llm_providers.py            # Compatibility shim for provider abstraction
├── research_agent/
│   ├── graph.py                    # LangGraph StateGraph builder & routing logic
│   ├── state.py                    # TypedDict ResearchState schema
│   ├── main.py                     # CLI implementation and pretty-printer
│   ├── statement_policy.py         # Stage 8: what may be said about each claim, and how firmly
│   ├── source_tiers.py             # Stage 8: reviewed source lists
│   ├── answer_template.py          # Stage 8: wording without an LLM, citations and notes
│   ├── shallow_synthesis.py        # Stage 8: checks of quoted sentences on the shallow route
│   ├── citation_validator.py       # Stage 8: checks every answer against its plan
│   ├── missed_actuals.py           # Stage 6: asks again when an actual figure was passed over
│   ├── explanation_quotes.py       # Stage 6: a reason needs a quote found on the cited page
│   ├── redaction.py                # Removes API keys and account IDs from logs and records
│   ├── synthesis_config.py         # Stage 8: limits, provider order, template-only switch
│   ├── evaluation/                 # Stage 8: benchmark questions, fact checklist and metrics
│   ├── nodes/
│   │   ├── llm_providers.py        # Multi-provider LLM registry & factory
│   │   ├── query_understanding.py  # Stage 1: Intent & entity extraction (Groq)
│   │   ├── difficulty_router.py    # Stage 2: Complexity routing (NVIDIA NIM)
│   │   ├── planner.py              # Stage 3: Query decomposition (Gemini)
│   │   ├── search_tracks.py        # Stage 4: Concurrent Tavily search tracks
│   │   ├── direct_answer.py        # Stage 5: Direct-knowledge answers (Groq)
│   │   ├── shallow_search.py       # Stage 5: Single-track search (Tavily)
│   │   ├── hybrid_retrieval.py     # Stage 5: BM25 + IndicSBERT RRF ranking
│   │   ├── evidence_store.py       # Stage 6: Evidence with stable IDs
│   │   ├── cross_verification.py   # Stage 6: Claims checked against evidence (Groq)
│   │   ├── sufficiency_check.py    # Stage 7: Decides whether to search again
│   │   ├── refinement_*.py         # Stage 7: Follow-up planning, search and verification
│   │   ├── source_quality.py       # Stage 8: Keeps the best pages of a shallow search
│   │   └── synthesis.py            # Stage 8: Final answer of every route
│   └── tests/                      # Offline tests; test_live_integration.py makes live calls
└── scripts/
    ├── benchmark_hybrid_retrieval.py
    ├── probe_embedding_model.py
    ├── probe_structured_output.py  # Diagnostic compatibility probe tool
    ├── probe_synthesis_schema.py   # Synthesis prompt probe (live only with --confirm-live)
    ├── run_live_evaluation.py      # Benchmark run and report (live only with --confirm-live)
    └── probe_verifier_quotes.py    # Verifier quote schema probe (live only with --confirm-live)
```

## Known limitations

- **Superseded forecasts:** a past forecast can still be shown, marked "forecast", beside the actual figure from the same organization. Only a forecast with the same metric, year and figures as an actual is left out.
- **Chinese number units:** 万 and 亿 are not read, so "2.453亿" does not match "245.3 million" and that page is not cited for the figure. To be handled together with the Hindi and Marathi units.
- **Organizations not in `organization_config.py`:** their own pages are not pinned for the verifier, and a missing figure from them is not reported.
- **Vendor figure or total:** a verifier may take one row of a table for its total. In the second PC run it claimed "Gartner reported 62.5 million PCs worldwide", which is Lenovo's row. That claim was not used, because the page writes 62,498 thousand, but a row quoted exactly would pass the figure check.
- **Shallow answers:** they rest on one search and one matching quote, without a cross-check. Their confidence is never above medium.
- **Shallow page slots:** pages are ordered by site, not by whether they answer the question. Pages on official domains that lack the answer can take most of the four slots and push out a page that has it.
- **Comparisons:** a comparison goes deep only if the router says so or query understanding labels it comparative. If both miss it, it stays shallow. One that the router calls "direct", such as "Is 7 larger than 5?", falls back to the shallow route when the model is unsure, not to the deep one.
- **Which is the highest:** such a question gets no comparison line. The answer only lists the figures it could check.
- **Which is higher:** code compares two named sides, only for one shared year, unit and metric. It checks electric vehicles for battery-electric versus plug-in hybrids included; other differences in definition are found only through a fixed word list. Questions about more than two sides get no comparison line.
- **Which electric vehicles:** the wording comes from the page's sentence closest to the claim. If only another sentence defines it, the answer says that we could not confirm it.
- **Independent sources:** when no known organization is cited or named for a figure, two sites still count as independent unless they are visibly copies of one story.
- **Timing test:** `test_search_tracks_runs_concurrently` allows 0.35 s and can fail when the computer is busy, for example when test files run in parallel. Rerun `test_search_tracks.py` alone to check.
- **Period of a reason:** a reason about another year is dropped. If its page does not show which year it means, it is kept with the note "we could not confirm this applies to 2024" and does not count as answering the question.
- **Verifier prompt size:** input is estimated (2 to 5% above three measured Groq calls) and held to 5,200 tokens by shortening low-tier and then unpinned pages. Pinned pages can still push it over, and the output length is not controlled.
- **Quoted reasons:** code checks that a quote is really on the cited page, is about the right organization, and that one quoted sentence states a cause for what the question compares. This uses a fixed English word list, so a cause worded differently is dropped. Two descriptions of a method are not a cause. Whether the quoted cause is the claim's own is still the verifier's judgement.
- **Missing figures:** the answer says which total, growth rate or share it did not find for a named organization. It knows only sales, registrations, deliveries, shipments and production, and it does not check that a share is for the region asked about.
- **Less precise later rounds:** a later round may replace a figure with a vaguer one, such as "17.1 million" with "exceeded 17 million". The earlier claim is kept only when it adds a figure, not when the same figure is more precise.
- **Totals in official tables:** a total that stands only in a table row, such as 247,646 thousand on Gartner's page, may not be read. The answer then says that the figure was not found.
- **Tracking links:** an official page reached through a newsletter or tracking link, such as `sendgrid.net`, is not recognized as the organization's own page and gets no priority.
- **Rejected wording that was correct:** the checks may refuse "European" for "Europe", or "International Energy Agency" for "IEA". The template sentence is used instead, so the answer stays correct but reads less smoothly.
- **Quarterly totals:** the verifier may read a quarter's total as the full year's, for example 331.7 million for IDC's smartphone shipments in 2024. This is caught only when the figure check fails; a page that writes the figure in the same form would pass.
- **Softened limits:** the verifier or the wording may turn "could reach up to 25%" into "could represent 25%". The checks compare figures, years, names and direction, not words such as "up to".
- **Results vary between runs:** the models and the search results differ from run to run, so the same question can be answered fully once and with gaps the next time. Compare runs by several questions, not by one.
- **Slow local ranking:** the pages are ranked by a model on this computer. In two runs of the same questions this step took 2 to 14 seconds and then 23 to 69 seconds per first pass. The likely reason is a busy or slowed-down computer.
- **"Why" questions in the benchmark:** no reference reasons are written down, so the evaluation cannot score whether a reason is right. It only shows whether one was given. These answers need grading by hand.

## Stage 7 stop reasons

The deep refinement loop exposes these named stop reasons in `ResearchState.stop_reason` and the CLI:

- `sufficient`: no refinement triggers remain, including the requirements below.
- `empty_plan`: the gate received no sub-queries, so nothing was researched.
- `unverified_after_retry`: verification remained unverified after another pass.
- `no_new_evidence`: a refinement search added no usable evidence.
- `no_progress`: the round did not improve the merged report's score.
- `budget_exhausted`: the refinement iteration cap was reached.
- `time_budget_exhausted`: the wall-clock budget was reached.
- `no_new_queries`: the planner returned no usable new queries.
- `planner_failed`: refinement planning failed.
- `search_failed`: refinement search failed.
- `reverification_failed`: verification after a refinement round failed.
