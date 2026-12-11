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
| 4 | LangGraph agent | **Done, awaiting commit approval** | — |
| 5 | FastAPI + Streamlit UI | Done locally, awaiting commit approval | — |
| 6 | Langfuse tracing + RAGAS evaluation | Not started | — |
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
| T10 | Live smoke, route-only eval, full eval, README | Done | Full eval passed 19/20 on 47 LLM calls |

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
6. Commit Phase 4: **NOT DONE**. Ask the user first.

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

## 7. Next steps, in order

1. Obtain approval to commit and push Phases 4 and 5 to `main`.
2. Phase 6: a `LangfuseTracer` implementing the `Tracer` protocol in `agent/trace.py`, and RAGAS
   on `AgentResult.contexts()`.
3. Phase 7: architecture and results docs.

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
  - Next: the user approves the commit and push of Phases 4 and 5, as two commits. Then plan
    Phase 6.
