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
| 6 | Langfuse tracing + RAGAS evaluation | Done (awaiting commit approval) | — |
| 7 | Architecture docs, design decisions, results | Not started | — |

Other commits: `869331f` (Workload Identity Federation for Anthropic), `b6ccf13` (configurable LLM
provider, Gemini default).

## 3. Phase 4 detail (current work)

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

Test suite: **470 passed** (`uv run pytest -q`).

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

## 3a. Phase 6 detail (current work)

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
| T10 | `eval_agent` tracing, tags, scores | In progress (Haiku) | |
| T11 | `scripts/eval_ragas.py` | Done (Haiku) | `--from-log` (repeatable), `--ids`, `--limit`, `--metrics`, `--max-calls 40`, `--delay 4`, `--dry-run`, `--no-cache`, `--push-scores`, `--trace-judge`, `--out`. 15 tests. Lead fix: `--push-scores` now turns Langfuse on even with `TRACING=none` |
| T12 | Integration, live stages A–C, README | Done (lead) | Every stage was run on day 1: 55 flash-lite calls and 37 Gemma calls, with no daily quota hit. Agent eval 18/20, then 20/20 after the fixes for a04 (SQL date rule, live re-run passed) and a13 (the language check ignores quotes). Median 5.0 s, p95 12.2 s. Judge on 16 samples: faithfulness 1.000, relevancy 0.879, utilization 0.994, recall 1.000 (n=13). Lead fixes: `EVAL_JUDGE_TIMEOUT_SECONDS=180`, `EVAL_JUDGE_MAX_TOKENS` 2048 to 4096, `--push-scores` forces Langfuse on, duplicate `eval` tag removed. README updated |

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
  free/local first.
- **Open questions from the Phase 4 plan, section 3:**
  - Should the fused plan+SQL mode be tried if the quota binds?
  - Phase 5 must serialise agent calls, because the shared psycopg connection and the MPS models
    are not thread-safe.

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

1. Commit Phase 6, after user approval.
2. Phase 7: architecture and results docs.
3. Optional:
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
  - Full suite: 629 passed. Nothing is committed yet; Phase 6 is ready to commit after approval.
