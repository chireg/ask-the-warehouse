# Progress tracker: Ask the Data Warehouse

This is the single source of truth for project status. Any model picking up the work reads
`AGENTS.md` first, then this file. Update it whenever a task changes state.

Last updated: 2026-12-11 (Codex).

## 1. What the project is

A chat assistant that answers business questions about the Olist Brazilian e-commerce dataset
(Kaggle). It combines:

- **text-to-SQL** over DuckDB tables;
- **RAG** over about 42k Portuguese customer reviews and 33 English knowledge chunks (metric
  definitions, data dictionary, data caveats);
- **citations** for every claim.

Repo: GitHub `chireg/ask-the-warehouse` (public), branch `main`.

## 2. Phase status

| Phase | Scope | Status | Commit |
|---|---|---|---|
| 0 | Repo skeleton, docker-compose, config | Done | `124ade7` |
| 1 | Ingestion: CSVs to DuckDB; reviews and docs to pgvector | Done | `b2e995a` |
| 2 | Retrieval: vector, BM25, hybrid, reranker | Done | `bbd41dd` |
| 3 | Text-to-SQL tool with guardrails | Done | `c8c980e` |
| 4 | LangGraph agent | Done | `d74be66` |
| 5 | FastAPI + Streamlit UI | Done | `d74be66` |
| 6 | Langfuse tracing + RAGAS evaluation | Done | `751dac6` |
| 7 | Architecture docs, design decisions, results | Done | see git log |

Other commits: `869331f` (Workload Identity Federation for Anthropic), `b6ccf13` (configurable LLM
provider, Gemini default).

## 3. Phase 4 detail (done)

Plan: `docs/plans/phase4-agent.md` (about 1,200 lines). Read sections 1 (design) and 2 (tasks)
before touching anything.

User decisions already made:

- `AGENT_MAX_LLM_CALLS=4` by default.
- No fused plan+SQL call.
- Conversation history is owned by the caller; there is no checkpointer.
- Regional language codes such as `pt-BR` map to `pt`.

| Task | What | Status | Notes |
|---|---|---|---|
| T1 | langgraph dependency, config, `"budget"` error kind, `agent/types.py` | Done | langgraph 1.3.2; `StateGraph(..., context_schema=)` and `Runtime` context work |
| T2 | `agent/budget.py`, `agent/trace.py` | Done | The cap is checked before each request; `reserve=1` keeps one call for the answer |
| T3 | `agent/evidence.py` | Done | 20 SQL rows, 80 chars per cell, 300 per review, 800 per knowledge chunk, 12k total |
| T4 | `agent/numbers.py`, `agent/citations.py` | Done | Removes unknown `[R9]` refs; flags numbers not found in the evidence; parses en and pt number formats |
| T5 | `agent/prompts.py`, `agent/plan.py` | Done | Planner system prompt is about 1.3k tokens |
| T6 | `SqlTool.ask(question, *, llm=None)` override | Done | Lets the agent pass its budgeted LLM to the SQL tool |
| T7 | `eval/agent_golden.jsonl` (20 questions), `agent/scoring.py` | Done | Routes: 8 sql, 5 retrieval, 3 both, 4 none. Numbers verified against DuckDB |
| T8 | `agent/graph.py`, `agent/agent.py` | Done | `Agent.ask` never raises. Deviation: with a cap of 3 a failed SQL cannot be repaired, so the canned "tools failed" answer is used (2 calls) |
| T9 | `scripts/eval_agent.py`, `scripts/ask.py`, `check_services` | Done | `--dry-run`, `--route-only`, `--max-calls`, `--delay`; refuses Anthropic without `--allow-paid` |
| T10 | `eval_agent` tracing, tags, scores | Done (Haiku) | Flags `--tracing`, `--run-name`, `--no-scores`, `--log/--no-log`. The default log is `eval/runs/<run>.jsonl`. Scores: BOOLEAN `eval_passed` and the `*_ok` checks, plus NUMERIC `eval_llm_calls` and `eval_retry_wait_s`. 8 tests. Lead fix: the duplicate `eval` tag is removed |

Test suite at the end of Phase 4: **470 passed**. Current count: see the latest session log entry.

### T10 status

1. Full suite green: **done** (444 passed).
2. Live smoke run, 6 Gemini calls: **done**.

   | Question | Route | Calls | Latency | Result |
   |---|---|---|---|---|
   | a01: late delivery rate | sql | 3 | 15.5 s | "6.77% [S1]", correct |
   | a07: late-delivery complaints | retrieval | 2 | 11.6 s | Cited `[R1]`–`[R8]` reviews |
   | a15: weather (off-topic) | none | 1 | 1.4 s | Polite refusal |

3. Route-only eval, 20 calls (`uv run python scripts/eval_agent.py --route-only --delay 4`):
   **done 2026-12-11.** Route accuracy 20 of 20 (100%), exact preferred route 100%, 20 calls,
   28,084 input and 2,597 output tokens, 1.5 s median latency.
4. Full eval: **done 2026-12-11** after user approval. The run covered all 20 questions
   with `gemini-3.5-flash-lite`, using 47 LLM calls plus 9 transport retries.
   It passed 19/20 (95%) and matched all 20 preferred routes. Unknown-reference and
   uncited rates were both 0%. The run used 59,110 input and 5,330 output tokens,
   with median/p95 latency of 7.0/16.4 s. Case `a14` failed the total GMV numeric check.
5. README update: **done**. Added agent usage, behavior, call and token estimates,
   and evaluation results. Marked Phase 4 complete in the roadmap.
6. Commit Phase 4: **done** in `d74be66`, together with Phase 5.

   Files to commit:
   - modified: `README.md`, `.env.example`, `pyproject.toml`, `uv.lock`, `scripts/check_services.py`,
     `src/warehouse_agent/config.py`, `src/warehouse_agent/llm.py`,
     `src/warehouse_agent/sql/tool.py`, `tests/test_config.py`, `tests/test_llm.py`,
     `tests/test_sql_tool.py`;
   - new: `src/warehouse_agent/agent/`, `eval/agent_golden.jsonl`, `scripts/ask.py`,
     `scripts/eval_agent.py`, `tests/agent_fakes.py`, `tests/test_agent*.py`,
     `tests/test_eval_agent.py`, `docs/plans/phase4-agent.md`, `AGENTS.md`, `CLAUDE.md`,
     `docs/PROGRESS.md`.

   Never commit `.env`.

## 3a. Phase 6 detail (done)

Plan: `docs/plans/phase6-observability-eval.md`. Read §1 (design) and §2 (tasks) first. The
user accepted every §3 recommendation except open question 4. For the judge model the user
chose **`gemma-4-31b-it`**, run through the Gemini API with the same key (see plan §1.10, "compat
mode"). The accepted recommendations:

- SDK `langfuse` v4 with server v3;
- an in-house RAGAS-lite judge;
- fused faithfulness;
- the 13 references;
- `TRACING` default `none`;
- retry bases of 0.5 s for 503 and 2 s for 429, with no timeout retries;
- background warm-up;
- no Langfuse datasets.

The live budget is about 85 Gemini calls plus 1 Gemma probe; it is still to be approved at T12.

Wave 3 models (user decision): T9 Sonnet, T10 and T11 Haiku, to save cost.

Waves: 1 = T1, T2, T3, T4 · 2 = T5, T6, T7, T8 · 3 = T9, T10, T11 · 4 = T12 (lead).

| Task | What | Status | Notes |
|---|---|---|---|
| T1 | `langfuse>=4.18,<5`; all Phase 6 settings; `.env.example`; `.gitignore` | Done | langfuse 4.18.0, otel 1.46.1. Deviation: the env pattern lookahead is now a validator (the pydantic regex engine has no lookahead). Suite 494 passed |
| T2 | Warm-up: `Agent.warmup`, API background warm-up, `/health` warm-up status, `--warmup` | Done | 0 LLM calls. `/health` reports `warmup` as disabled, pending, done or failed, plus `warmup_ms`. `--warmup/--no-warmup` on ask.py and eval_agent.py. `warmup_s` is in every eval log record. 11 tests |
| T3 | Retry reasons and wait time in `llm.py`, `LLMCall`, budget, eval summary; 503 base 0.5 s, 429 base 2 s | Done | Reasons `http_429/500/503/504/529`, `timeout`, `connection`; logged at INFO. Anthropic uses our own retry loop (SDK `max_retries=0`). `GeminiLLM(compat=True)` is the Gemma mode, and `get_llm` does not set it, so the judge builder must. 24 tests. Wave 1 suite: 529 passed |
| T4 | Judge metrics, prompts, cache (`src/warehouse_agent/judge/`) | Done | 16 tests; `PROMPT_VERSION=ragas-lite-v1`; extra `answer_judge_schema(max_claims)` |
| T5 | Tracer `node_start`/`llm_start`, node `detail`, `plan_only` tracing | Done | `llm_start` is emitted after the cap check, so a refused call emits nothing. `detail` per node: plan dict; SQL text and row count; retrieval queries and citations; check results. Older tracers are tolerated through `getattr`. 10 tests |
| T6 | Golden references for context recall (13 cases) | Done | All numbers checked in DuckDB. a04 wording now says it excludes canceled and unavailable orders (the number is unchanged; 45,101 if they are included). 4 tests |
| T7 | Judge samples and runner | Done | 2 calls per eligible question. Builds only `GeminiLLM` with `compat`. No key means a config error before any call. Invalid output is never cached. 28 tests. Note for T12: a perfect `context_utilization` shows 0.9999999999 (the 1e-10 term), so round it in display |
| T8 | `LangfuseTracer`, `build_tracer` | Done | SDK names checked against 4.18. Trace id = run_id. Generations carry usage and retry metadata. Tags `route:`/`status:` are set at the end of the run. `capture_content=False` mode. Flush and shutdown are bounded. 24 tests, including an offline real-SDK export |
| T9 | Wiring: `from_settings`, `ask.py`, `check_services`, end-to-end fake test | Done | `from_settings(trace_tags=)` builds and owns the tracer. API tags `api`, CLI tags `cli`. `ask.py --tracing`. New check_services line "Tracing". 8 tests. To verify at T12: the trace URL that `ask.py` prints uses project slug `ask-the-warehouse`, but Langfuse URLs use the project id |
| T10 | `eval_agent` tracing, tags, scores | Done (Haiku) | Flags `--tracing`, `--run-name`, `--no-scores`, `--log/--no-log`; 8 tests; lead removed the duplicate `eval` tag |
| T11 | `scripts/eval_ragas.py` | Done (Haiku) | `--from-log` (repeatable), `--ids`, `--limit`, `--metrics`, `--max-calls 40`, `--delay 4`, `--dry-run`, `--no-cache`, `--push-scores`, `--trace-judge`, `--out`. 15 tests. Lead fix: `--push-scores` now turns Langfuse on even with `TRACING=none` |
| T12 | Integration, live stages A–C, README | Done (lead) | A1 was checked through the Langfuse public API: the trace tags were `agent, cli, route:sql, status:answered`, so the end-of-run tags merge on server v3. Every stage was run on day 1: 55 flash-lite calls (A1–A3 5, B1 8, C1 39, a04 re-run 3) and 37 Gemma calls (check 1, B2 4, a07 retry at 180 s 2, C2 25, final re-judge 5), with no daily quota hit. Agent eval 18/20, then 20/20 after the fixes for a04 (SQL date rule, live re-run passed) and a13 (the language check ignores quotes). Median 5.0 s, p95 12.2 s. Judge on 16 samples: faithfulness 1.000, relevancy 0.879, utilization 0.994, recall 1.000 (n=13). Lead fixes: `EVAL_JUDGE_TIMEOUT_SECONDS=180`, `EVAL_JUDGE_MAX_TOKENS` 2048 to 4096, `--push-scores` forces Langfuse on, duplicate `eval` tag removed. README updated |

## 3b. Phase 7 detail (done)

Plan: `docs/plans/phase7-docs.md` (user decisions in §6). Docs only, 0 LLM calls.
Decisions: slim the README to about 180 lines; 17 ADRs; commit the eval snapshot
`eval/results/phase6/`; no license; chat and Langfuse screenshots (the user supplies the
Langfuse one); CI if the suite passes in a fresh clone.

| Task | What | Status |
|---|---|---|
| T1 | `docs/architecture.md` (D1–D5) | Done: 450 lines; the D2 graph check passes |
| T2 | ADR index + 0001–0005 | Done |
| T3 | ADRs 0006–0011 | Done. For T7 to verify: the a14 wording in 0009 and the history truncation figures in 0011 |
| T4 | ADRs 0012–0017 | Done |
| T5 | `docs/results.md` | Done: 366 lines. Every recorded number re-derived and matched. a13 passes on an offline re-score (no live re-run) |
| T6 | `tests/test_docs.py` | Done: 5 checks (links, mermaid, settings, CLI flags, graph sync) plus planted-mistake self-tests; 0.36 s |
| T7 | Cross-check every number and name | Done (Sonnet): about 160 numbers checked, 0 unverified, secret scan clean; fixes applied to ADR-0005, 0009, 0011, 0013, 0014, `results.md` and `architecture.md` |
| T8 | Slim the README | Done: 199 lines; moved-to checklist verified; links `docs/assets/chat.webp` |
| T9 | Lead: review, CI, chat screenshot, PROGRESS, commit | Done. README status, roadmap and CI badge; screenshot retaken with USD; ADR-0018 for the chat display changes made during user testing (USD, review translation). Earlier: `.github/workflows/tests.yml` (uv sync --locked, pytest, no secrets); `docs/assets/chat.webp` (58 KB, headless Chromium, offline GMV example, 0 LLM calls); the CI check in a fresh clone (588 passed, 41 skipped), and an `--allow-paid` guard added to `scripts/eval_sql.py` with 3 tests (user approved; ADR-0005 must now say all three scripts are guarded) |

## 4. Architecture at a glance

- **Data:**
  - DuckDB `data/warehouse.duckdb`: 9 tables (orders 99,441, order_items 112,650,
    order_payments 103,886, order_reviews 99,224, customers 99,441, sellers 3,095,
    products 32,951, category_translation 71, geolocation 1,000,163).
  - Postgres 17 + pgvector, run by docker compose. The `documents` table holds 42,429 reviews and
    33 knowledge chunks as `vector(768)`, with an HNSW cosine index.
  - Docker also runs self-hosted Langfuse v3 (ClickHouse, Redis, MinIO).
- **Embeddings:** `intfloat/multilingual-e5-base`, run locally on Apple MPS, with `query: ` and
  `passage: ` prefixes.
- **Retrieval** (`src/warehouse_agent/retrieval/`): `Retriever.search(query, k, mode, filters,
  rerank)`. The default is vector + local cross-encoder rerank
  (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`). BM25 (bm25s) and RRF hybrid are available.
- **LLM layer** (`src/warehouse_agent/llm.py`): our own thin wrapper, not LangChain chat models.
  - `complete(system, prompt, *, schema, max_tokens) -> LLMResponse`.
  - Implementations: `GeminiLLM` (default), `AnthropicLLM` (paid, never called live) and
    `FakeLLM`.
  - The 429 handling honours `retryDelay`. A used-up daily quota fails fast.
- **Text-to-SQL** (`src/warehouse_agent/sql/`):
  - `guard.py`: sqlglot validation — one SELECT only, a table allowlist, file and metadata
    functions denied, `LIMIT` forced.
  - `executor.py`: a read-only DuckDB sandbox with external access off, locked config and an
    `interrupt()` timeout.
  - `context.py`: schema and knowledge prompt context.
  - `tool.py`: `SqlTool`, `ask_sql`, `run_sql`, plus the repair loop.
- **Agent** (`src/warehouse_agent/agent/`): a fixed LangGraph DAG,
  `plan -> sql? -> retrieve? -> answer -> check -> finish`.
  - The planner makes 1 JSON call: route `sql | retrieval | both | none`, language, rewritten
    queries and filters.
  - Evidence is bounded. Refs are `S1` (SQL), `K1..` (knowledge docs) and `R1..` (reviews).
  - Citation and number checks are deterministic.
  - About 2.6 LLM calls per question on average; a hard cap of 4.
  - A `Tracer` protocol is ready for Langfuse (Phase 6). `AgentResult.to_dict()` is the API body
    for Phase 5.

## 5. Key results so far

- **Retrieval** (Phase 2): vector + rerank. Knowledge MRR 0.927; review score agreement 95.0%;
  review keyword 86.2%; 207 ms median latency.
- **Text-to-SQL** (Phase 3) on `gemini-3.5-flash-lite`: 19 of 20 golden questions correct
  (95%), 20 LLM calls, 41.5k input tokens, 2.4 s median latency. The one failure (q15) excluded
  canceled orders; that is a defensible reading.
- **Agent** (Phase 4): see T10 above.
- **Phase 6 re-run** (traced): 20/20 after fixes; median/p95 latency 5.0/12.2 s, down from
  7.0/16.4 s. RAGAS-style scores (Gemma judge, 16 samples): faithfulness 1.000, answer relevancy
  0.879, context utilization 0.994, context recall 1.000.

## 6. Important facts and gotchas

- **Gemini free tier:** `gemini-3.5-flash` allows only **20 requests per day per model**. That is
  why the default switched to `gemini-3.5-flash-lite`, whose exact daily limit is unknown; check
  it in AI Studio. Daily quotas reset at midnight Pacific time. 429 retries for per-minute limits
  are normal.
- **Anthropic:** Workload Identity Federation is set up and works, but the account has no
  credits. Do not call it.
- **Run order:**
  1. `docker compose up -d` for Postgres and Langfuse.
  2. `uv run python scripts/check_services.py`: every line should say OK.
  3. Ingestion (`scripts/ingest.py`) holds a write lock on DuckDB, so don't run it while queries
     are running.
- **Useful commands:**
  - `uv run pytest -q`
  - `uv run python scripts/ask.py "question"`: 1 to 4 live calls.
  - `uv run python scripts/eval_sql.py --dry-run`: no LLM.
  - `uv run python scripts/eval_agent.py --dry-run`: no LLM.
  - `uv run python scripts/eval_retrieval.py`: no LLM.
- **Rejected options:** translating reviews with Claude, because of cost. The user wants
  free/local first. (Later: the chat translates cited reviews for display with flash-lite,
  see ADR-0018. The index and the agent still use Portuguese.)
- **Open questions from the Phase 4 plan, section 3** (superseded):
  - Should the fused plan+SQL mode be tried if the quota binds? Still open; see §7.
  - Phase 5 must serialise agent calls, because the shared psycopg connection and the MPS models
    are not thread-safe. Resolved in Phase 5: the API holds one lock (ADR-0012).

- **Latency profile (2026-12-11, 8 Gemini calls, `a02`, `a07`, `a12`):**
  - The first search after startup took 9.3 s, because it loads the embedding model and the reranker.
    Warm searches take 160 ms with rerank and 15 ms without; the retrieve node takes about 0.3 s.
  - Warm Gemini flash-lite calls take 1.0 to 1.3 s each (plan, sql and answer alike).
  - Warm totals: 2.6 s for retrieval, 3.7 s for both, 9.4 s for SQL. The SQL figure includes 2
    transport retries that turned a 1 s call into 6.6 s.
  - The check and finish nodes and the graph overhead are about 0 ms.
  - So the latency comes from cold start and from retries, not from steady-state work. Next fixes:
    warm the models at API startup, and log the reason for each retry (429 or 503).

## 7. Next steps, in order

1. Phases 0 to 7 are done and pushed.
2. The user may add a Langfuse trace screenshot as `docs/assets/langfuse-trace.*` and link it
   from the README.
3. Done: the user confirmed that the Mermaid diagrams in `docs/architecture.md` render on GitHub,
   and the `tests` workflow passes.
4. Optional:
   - fused plan+SQL call to save about 1.1 s on SQL questions;
   - Langfuse datasets;
   - a ragas library comparison on 2 samples.

## 8. Session log (newest last)

- **2026-12-11, Claude Opus 5.5**
  - Phase 3 finished and pushed (`c8c980e`).
  - Phase 4 planned (Opus) and T1–T9 implemented (Sonnet subagents in waves), each wave reviewed.
  - T10: smoke run done (6 calls); route-only eval 20 of 20 correct (20 calls).
  - Wrote `AGENTS.md`, `CLAUDE.md` and this tracker for the handoff.
  - Nothing from Phase 4 is committed yet.
  - Next: the full eval (needs the user's approval), the README, then the commit.

- **2026-12-11, Codex**
  - Confirmed the uncommitted Phase 4 handoff and reran the offline suite (444 passed).
  - Ran the approved full Gemini evaluation (47 calls, 19/20 passed) and finished
    the Phase 4 documentation in `README.md`.
  - No Phase 4 implementation files are half-done. The GMV case `a14` remains a
    recorded evaluation failure.
  - Next: commit and push Phase 4 to `main` after explicit user approval, then write
    the Phase 5 plan.

- **2026-12-11, Codex, GMV investigation**
  - Added optional per-case JSONL logging to `scripts/eval_agent.py`. A replay showed
    the correct SQL total reached the model as `1.34944e+07`. It answered with .00 cents,
    yet passed because it also provided a matching rounded amount in millions.
  - Fixed the loss of precision in `agent/evidence.py`. The next live a14 answer
    matched R$13,494,400.74. Both replays together used 6 Gemini calls plus 1 retry.
    The original failed response was never logged. Full offline suite: 445 passed.
  - Work complete and uncommitted. Next: obtain approval to commit and push Phase 4.

- **2026-12-11, Codex (Astra and Sol), Phase 5**
  - Implemented the local FastAPI service and Streamlit chat following
    `docs/plans/phase5-web.md`. The service serializes requests to one lazy agent.
  - Built the approved responsive liquid-glass conversation and source inspector
    with a local WebP background, an offline labeled example, and real API follow-ups.
  - Full suite: 470 passed. Verified desktop and mobile Chromium flows with a fake
    API and checked both service startup endpoints. Zero live LLM calls in Phase 5.
  - No unfinished implementation. Phases 4 and 5 are local. Next: obtain approval
    to commit and push, then plan the Phase 6 tracing and evaluation work.

- **2026-12-11, Claude Opus 5.5, pickup after Codex**
  - Verified the Codex state: full suite 470 passed. A secret scan of the working tree found no
    keys or account IDs; `.env` is git-ignored.
  - Reviewed Phase 5 briefly. The API and chat bind to 127.0.0.1, the API serialises agent calls
    with a lock, and requests use strict pydantic models.
  - With the user's approval, committed Phases 4 and 5 in one commit and pushed it (`d74be66`).
  - Next: plan Phase 6 (Langfuse tracing and RAGAS).

- **2026-12-11, Claude Opus 5.5, Phase 6**
  - Ran a latency profile (8 calls): the cold model load took 9.3 s, and retries caused the
    spikes. This led to the warm-up and retry-logging tasks.
  - The Opus plan is `docs/plans/phase6-observability-eval.md`. The user chose Gemma 4 31B as
    the judge (§1.10).
  - Waves 1–2 ran on Sonnet. In wave 3, T9 ran on Sonnet, and T10 and T11 on Haiku to save cost.
    Each wave was reviewed and the full suite run.
  - Live runs on day 1: 92 calls (55 flash-lite, 37 Gemma). The agent eval passed 20/20 after
    fixing a04 (the SQL date rule) and a13 (quotes in the language check).
  - The Gemma judge needed its own 180 s timeout and a 4096-token output cap.
  - Full suite: 629 passed. Committed and pushed as `751dac6` with user approval. Next: Phase 7.
- **2026-12-11, Claude Opus 5.5, chat USD display (user request, outside the Phase 7 plan)**
  - The chat now shows money in USD. It multiplies BRL amounts by a fixed rate,
    `USD_PER_BRL` (default 0.18, a recent rate chosen by the user). The change is in
    `scripts/chat.py`, `config.py` and `.env.example`.
  - Display only. The data, the agent's answer text, the history sent to the API, the checks
    and the evals all stay in BRL. Raw SQL tables are captioned as BRL.
  - Known gaps: R$ amounts without two decimals (e.g. "R$13 million") are not converted.
    `docs/assets/chat.webp` still shows R$.
  - Tests: 2 new and 1 updated in `tests/test_chat.py`. Full suite: 732 passed. Not committed.
- **2026-12-11, Claude Opus 5.5, unreadable review sources and translation (user report)**
  - **Issue:** in the chat's sources panel, cited customer reviews were almost invisible.
    They were also shown only in Portuguese.
  - **Cause:** the `.st-key-sources pre span` rule in `scripts/chat.css` gives SQL code
    near-white text (`#edeaff`). `st.text` output matched that rule too.
  - **Fix:** a new CSS rule for `[data-testid="stText"]` in the sources panel uses dark ink.
  - **Translation:** new `src/warehouse_agent/translate.py` (`Translator`) and an API endpoint,
    `POST /translate`. Both chosen by the user.
    - Gemma (`gemma-4-31b-it`, the judge model) runs through the Gemini API in compat mode.
    - It makes 1 call per answer that cites reviews, batching every cited review.
    - It runs only when that answer's sources are shown. The result is cached on the turn and
      in an in-memory cache in the API.
  - **Display:** the chat shows the English text, the Portuguese original below it in muted
    italics, and the review's score, date, category and state as a caption.
  - **Failure handling:** if translation fails, the chat shows the original with a caption.
    It never blocks the answer.
  - **Scope:** display only. The agent, its checks and evals never see the translations.
  - **Settings:** `TRANSLATE_REVIEWS`, `TRANSLATE_MODEL`, `TRANSLATE_COMPAT`,
    `TRANSLATE_MAX_TOKENS`, `TRANSLATE_TIMEOUT_SECONDS`, `TRANSLATE_MAX_ITEMS`,
    `TRANSLATE_MAX_CHARS`.
  - **Tests:** 8 new in `tests/test_translate.py`. Full suite: 740 passed.
  - **Not done:** not tried live yet, not committed. `docs/architecture.md` and the README do
    not mention `/translate` yet. Add an ADR (0018) with the Phase 7 wrap-up.
- **2026-12-11, Claude Opus 5.5, chat text invisible in dark mode (user report)**
  - **Issue:** the user's question bubble and the "Warehouse" label were almost invisible.
  - **Cause:** with the operating system in dark mode, Streamlit switches to its dark theme and
    draws light text. The glass design is light-only, so that text vanished on the light panels.
    This was probably also behind the faint review text.
  - **Fix:** new `.streamlit/config.toml` pins `[theme] base = "light"`. `scripts/chat.css`
    also gives the conversation text, the "Warehouse" label and the title explicit dark ink.
  - **Check:** a headless Chromium screenshot taken with a dark colour scheme reads correctly.
    Not committed.
- **2026-12-11, Claude Opus 5.5, translation caching (user request)**
  - **Issue:** new questions in the same conversation triggered new `/translate` requests.
  - **Chat:** `st.session_state.review_translations` keeps translations for the whole
    conversation, keyed by review citation. Answer refs (R1, R2, ...) are renumbered per
    answer, so the key is the citation, not the ref.
    - Only reviews not yet translated are sent.
    - If every cited review is known, no request is made.
    - "New chat" clears the cache.
  - **API:** `TranslationCache` in `translate.py` keeps an in-memory LRU plus a disk cache at
    `TRANSLATE_CACHE_DIR` (default `.cache/translate`, gitignored).
    - It is keyed by sha256 of model, prompt version and text, so it survives API restarts.
    - Each request logs "Review translation: N cached, M sent to the model".
  - **Logging:** `api.py` now attaches an INFO handler to the `warehouse_agent` logger when the
    host has not configured logging. Before this, uvicorn hid the package's INFO lines,
    including the Phase 6 retry logs.
  - **Tests:** 3 new. Full suite: 743 passed. Not committed.
- **2026-12-11, Claude Opus 5.5, translation speed: Gemma + prefetch tested live (user choice)**
  - **Built:** `TRANSLATE_PREFETCH` (default true). After `/ask` answers, the API starts
    translating the cited reviews in a background thread.
    - `Translator` tracks texts already being translated. A second request waits for that
      call instead of making another.
    - The chat and the API share `review_texts()`, so they send the same texts and the
      cache matches.
    - 4 new tests. Full suite: 747 passed.
  - **Live test** (scratch script, test APIs on 8003/8004, empty caches):
    - Prefetch off: answer 7.5 s, then the translation of 8 reviews took 54 s (one 503 retry).
    - Prefetch on: answer 17.6 s. The prefetch call timed out at 90 s. The chat request
      waited on it as designed, and got nothing back.
    - Same 8 reviews, direct calls: `gemma-4-31b-it` took 51.4 s (8/8 translated).
      `gemma-4-26b-a4b-it` took 44.9 s and returned invalid output.
    - Live calls used: about 2–8 flash-lite and 4 Gemma.
  - **Conclusion:** Gemma on the free API takes 45–90 s per batch. Prefetch hides only the
    seconds a user spends reading the answer, so it cannot make Gemma fast.
  - **Known gap:** if the call being waited on fails, the waiting request returns nothing
    instead of trying again itself.
  - **Next:** the user decides between flash-lite and a local MarianMT model. Not committed.
- **2026-12-11, Claude Opus 5.5, translation switched to flash-lite (user choice)**
  - **New defaults:** `TRANSLATE_MODEL=gemini-3.5-flash-lite`, new
    `TRANSLATE_THINKING_LEVEL=minimal`, `TRANSLATE_COMPAT=false`,
    `TRANSLATE_TIMEOUT_SECONDS=30` (was 90). Prefetch stays on.
  - **Live:** 1 call translated the same 8 reviews in 3.5 s (8/8). Gemma 31B took 51.4 s.
  - **Cost:** translation now uses the same daily quota as the answers. That is 1 extra call
    per answer that cites reviews not seen before.
  - **Gap closed:** if the request being waited on fails, the waiting request now tries once
    itself.
  - **Tests:** 2 new. Full suite: 749 passed. Not committed.
- **2026-12-11, Claude Opus 5.5, Phase 7 finished**
  - T9 done:
    - README status, roadmap tick, CI badge, and notes on USD display and translation;
    - `architecture.md` updated (D1, component table, settings, known limits);
    - ADR-0018 written, covering the chat display changes;
    - `docs/assets/chat.webp` retaken, now showing US$;
    - stale tracker entries fixed (section headings, the T10 row, old open questions).
  - Committed and pushed with user approval (one commit: Phase 7 docs plus the chat changes from
    user testing).
- **2026-12-12, Claude Opus 5.5, answer latency: backup request and fallback model (user request)**
  - **Diagnosis:** from Langfuse traces of 8 chat questions (0 LLM calls to read them).
    - Calls are small: about 1.5k tokens in, 50–450 out.
    - The same call took 1.3–10.6 s. 5 of 15 calls had 503 retries.
    - So the latency is free-tier variance, not this code.
  - **Built** in `GeminiLLM`, agent only (`get_llm`); translation and the judge are unchanged:
    - `GEMINI_FALLBACK_MODELS` (default `gemini-3.1-flash-lite`): on 429 or 5xx, switch at
      once with no wait. The backoff applies only after the fallbacks are used up.
    - `LLM_HEDGE_AFTER_SECONDS` (default 3): if no answer arrives by then, send the same
      request to the first fallback model and keep the first answer.
    - Both are recorded in `retry_reasons` (`fallback_http_<code>`, `hedge`) without using up
      `LLM_MAX_RETRIES`. `LLMResponse.model` is the model that answered.
    - 6 tests. Full suite: 759 passed.
  - **Live eval** `p7-hedge`: 20/20 questions, 48 agent calls plus 16 extra requests (13
    hedges, 3 fallbacks).
    - Pass 17/20. Median 6.3 s, p95 12.5 s. Phase 6 was 5.0/12.2 s, but on another day, so this
      is not a fair comparison.
    - Hedged calls took 3.2–6.2 s (one took 11.6 s). Earlier today, slow calls took 7–10 s.
    - Failures: a05 and a06 (main model, other SQL readings) and a14 (the SQL came from the
      fallback model and used payments instead of item prices).
  - **Not done:** a same-day baseline run with both off, for a fair comparison. Not committed.
  - **Baseline attempts, both invalid:**
    - `p7-baseline`: a DNS outage from a12 onwards. It also turned out that a blank
      `GEMINI_FALLBACK_MODELS=` does not turn the fallback off, because of
      `env_ignore_empty=True`. To turn it off, set it to the main model.
    - `p7-baseline2`: OrbStack (Docker) stopped answering mid-run. Search failed from a08 and
      Langfuse was unreachable. `docker compose ps` hung for more than 2 minutes.
    - Added `LLM_HEDGE_SAME_MODEL` (default false) for the 2-second variant. 1 test. Full
      suite: 760 passed.
  - **Next:** restart OrbStack (user), then run the baseline and the 2-second same-model
    variant back to back.
  - **Fair comparison** after the OrbStack restart. Runs back to back, 47 agent calls each:
    - `p7-baseline3`, both off: 19/20, median 3.5 s, p95 18.7 s. Slowest 48.2 s (a 429 wait).
      4 retries.
    - `p7-hedge2s`, backup to the main model after 2 s, fallback on: 20/20, median 3.1 s,
      p95 3.9 s, slowest 6.4 s. 2 fallbacks on 429, 1 on 503, 1 backup.
    - The gain comes mostly from the fallback on 429: no 18–48 s waits.
    - Single runs on a calm free-tier day.
  - **New defaults:** `LLM_HEDGE_AFTER_SECONDS=2`, `LLM_HEDGE_SAME_MODEL=true`. Added to the
    `architecture.md` settings table. Not committed.
  - Committed and pushed with user approval.
  - The user confirmed on 2026-12-12 that the Mermaid diagrams render on GitHub. Next step:
    only the optional items in section 7.
