# Phase 7 (Architecture docs, design decisions, results): Implementation Plan

Phase 7 adds docs only. It adds no features and makes no live LLM calls, so it costs nothing. The output is:

- `docs/architecture.md`
- `docs/decisions/` (an index plus 17 ADRs)
- `docs/results.md`
- a slimmer `README.md`
- an offline doc-lint test, `tests/test_docs.py`
- a `docs/PROGRESS.md` update

## 0. What I checked (read-only)

- I read `AGENTS.md`, all of `docs/PROGRESS.md` and all 470 lines of `README.md`. I read the design, risk and open-question sections of `docs/plans/phase{2,3,4,6}*.md` and all of `phase5-web.md`.
- I looked at the code: `config.py` (every `Settings` field), `agent/graph.py` (`build_graph()`), `api.py`, `llm.py`, the argparse flags in every script, `docker-compose.yml` and `.gitignore`.
- **Graph ground truth** (`agent/graph.py` `build_graph()`):
  - `START→plan`
  - `plan→{sql, retrieve, finish}` through `route_after_plan`
  - `sql→{retrieve, answer}` through `route_after_sql`
  - `retrieve→answer→check→finish→END`
  - `graph.py` imports only langgraph and the project modules, with no model loading. So `build_graph().get_graph()` is cheap and can be used in a test.
- **Eval logs are git-ignored.** `.gitignore` has `eval/runs/` and `.cache/`. The local logs that exist are:
  - `p6-subset.jsonl` (3), `p6-rest.jsonl` (17), `p6-fix-a04.jsonl` (1)
  - `ragas-p6-final.jsonl` (16), `ragas-p6-full.jsonl` (16)
  - 3 small ragas subset files

  Readers of the public repo cannot see per-case results today. See open question 4.
- **Per-case RAGAS scores, re-derivable offline** from `eval/runs/ragas-p6-final.jsonl`:
  - faithfulness is 1.0 for all 16 cases;
  - relevancy is 0.0 for a11 and between 0.872 and 0.987 for the other 15;
  - utilization is 0.903 for a08 and 1.0 for the rest;
  - recall is 1.0 on 13 cases and None for a07–a09.

  The mean relevancy without a11 must be computed in T5, not guessed.
- **No `LICENSE` file** exists in the public repo (open question 6).
- **No `.github/workflows/`** directory exists in the tree, although commit `b8e1a6f` added a WIF workflow at some point.
- **Every commit is dated 2026-12-11**, including the eval runs.
- **Inconsistencies to fix** (the T7/T9 cross-check must confirm each):
  1. The README intro says "~100k free-text customer reviews". Facts: `order_reviews` has 99,224 rows; 42,429 reviews have text and are embedded. The intro should say about 42k reviews with text.
  2. The README Setup comment says "installs Python 3.11+". `pyproject.toml` has `requires-python = ">=3.11"`, `AGENTS.md` says 3.12, and the plan-2 notes say `.venv` is 3.12. Make the docs consistent: they need 3.11+ and were developed on 3.12.
  3. Stale entries in `docs/PROGRESS.md`:
     - The §3 heading says "Phase 4 detail (current work)".
     - The §3 line "Test suite: **470 passed**" is stale; the latest is 629.
     - The §3a T10 row still says "In progress (Haiku)", while T12 says it is done.
     - §6 lists open questions that later phases resolved.
  4. The README agent mermaid labels the `Plan→Finish` edge "none or planner failure". That is right for an `LLMError`. Invalid planner JSON goes instead to a fallback `retrieval` plan (Phase 4 §1.9). The docs must say this precisely.
  5. Phase 6 plan §1.5 and §3.4 still describe a "same model as judge" bias. §1.10 superseded that with Gemma. ADRs must cite §1.10, not §1.5's original text.
  6. The README Phase 4 table reports the original 19/20. The Phase 6 "20/20" is not one clean run:
     - 18/20 in the p6 run;
     - plus a04, which passed on a live single-case re-run (`p6-fix-a04.jsonl`);
     - plus a13, fixed by a change to the scoring check.

     `results.md` must state this exactly. T5 must check how a13 got to "pass": an offline re-score of the logged answer, or a re-run. Use `agent/scoring.py` on the `p6-rest.jsonl` record; it costs 0 calls.

## 1. Design

### 1.1 Doc set

| File | Audience | Purpose | Target length |
|---|---|---|---|
| `README.md` (slimmed) | Hiring managers, first-time visitors | What it is, a sample answer, results at a glance, overview diagram, quick start, links | 170–200 lines |
| `docs/architecture.md` | Engineers, AI agents | Components, request flow, data flow, trust boundaries, failure modes, concurrency, observability, key settings | 350–450 lines |
| `docs/decisions/README.md` | Everyone | ADR index, one line per ADR, plus the ADR template | 40 lines |
| `docs/decisions/NNNN-*.md` (17 files) | Engineers | One decision per file | 40–110 lines each |
| `docs/results.md` | Engineers, hiring managers | Every eval number with date, model, calls, method, limits, failure analysis, how to reproduce | 300–400 lines |
| `tests/test_docs.py` | CI / future agents | Offline lint: links, mermaid, graph-diagram sync, setting names, CLI flags | about 150 lines |
| `docs/PROGRESS.md` | AI agents | Phase 7 rows, session log, stale-entry fixes | edits |

Rules for where content lives:

- Every fact removed from `README.md` must land in exactly one of the new docs. T8 produces a moved-to checklist.
- `docs/knowledge/*` stays unchanged. It is the RAG corpus, and editing it changes the embeddings and retrieval results.
- `docs/plans/*` stay unchanged as a historical record. ADRs link to them.

### 1.2 ADR format (lightweight MADR)

File name: `docs/decisions/NNNN-kebab-title.md`. Each ADR has these sections:

```
# NNNN. <Decision as a short statement>

- Status: Accepted (<date>) | Superseded by NNNN
- Phase: <n>  ·  Sources: <links to plan sections / PROGRESS / README / code paths>

## Context
<3–8 sentences: the constraint that forced a choice. Numbers with sources.>

## Options considered
| Option | For | Against |
|---|---|---|

## Decision
<1–3 sentences.>

## Consequences
- Positive: ...
- Negative / accepted costs: ...
- Measured outcome: <eval number with link to results.md, if any>

## Revisit when
<the concrete trigger, e.g. "the flash-lite daily quota binds">
```

Rules:

- Use only options and reasons recorded in the sources. If a rationale is not written anywhere, the ADR says "Rationale recorded retroactively in Phase 7" and lists only facts that can be checked. This applies to ADR-0001.
- No marketing words. Each ADR states at least one negative consequence.

### 1.3 ADR list

| # | Title | Main sources |
|---|---|---|
| 0001 | DuckDB for analytics; Postgres + pgvector only for vectors | PROGRESS §4; Phase 3 §1.4 (sandbox settings: `enable_external_access`, locked config, `interrupt()`), §3.6 (file lock); README Ingestion. **Retroactive rationale.** |
| 0002 | Local `multilingual-e5-base` embeddings; reviews stay in Portuguese, no translation | PROGRESS §4 and §6 ("translating reviews with Claude rejected, cost"); README Ingestion/Retrieval; Phase 2 §0 |
| 0003 | Retrieval default is vector + local cross-encoder rerank; BM25 and hybrid stay available | README retrieval table; Phase 2 §3 risks 1–2; `config.py` `retrieval_mode`, `rerank_enabled`, `reranker_model` |
| 0004 | Own thin LLM wrapper instead of LangChain chat models | Phase 3 §1.2; Phase 4 §1.1 points 2–3; `llm.py` |
| 0005 | Gemini free tier (`gemini-3.5-flash-lite`) by default; the Anthropic path is tested only with fakes and needs `--allow-paid` | commit `b6ccf13`; PROGRESS §6; README Text-to-SQL cost paragraph; Phase 3 §3.1 and §3.8; Phase 4 §3.12; AGENTS.md |
| 0006 | Fixed plan-then-execute LangGraph DAG, not a ReAct tool loop | Phase 4 §1.1, §1.3 (sequential steps, not parallel) and §3.11 |
| 0007 | Per-question LLM call cap `AGENT_MAX_LLM_CALLS=4` with `reserve=1`; no fused plan+SQL call | Phase 4 §1.4, §1.5, §3.1, §3.2; PROGRESS §3 user decisions |
| 0008 | SQL safety in depth: sqlglot guard plus a sandboxed read-only DuckDB, with the regenerated AST as the executed SQL | Phase 3 §1.3, §1.4, §3.2, §3.4, §3.5; README guardrail list |
| 0009 | Deterministic citation and number checks that warn, not block, and no verifier LLM call | Phase 4 §1.7, §3.5; `agent/citations.py`, `agent/numbers.py`; the a14 finding |
| 0010 | Bounded, fenced evidence: caps on what the answer LLM sees and what goes to Google | Phase 4 §1.6, §3.3, §3.4; `agent_*` settings; README evidence caps |
| 0011 | Caller-owned conversation history, no checkpointer | Phase 4 §1.10; PROGRESS §3 user decisions; Phase 5 plan |
| 0012 | One API process that serialises agent calls with a lock; everything binds to 127.0.0.1 | Phase 4 §3.10; Phase 2 §3.7; Phase 5 plan; `api.py` (`threading.Lock`); docker-compose ports |
| 0013 | Langfuse: self-hosted server v3 with Python SDK v4 (not a v5 upgrade); tracing off by default and never on the critical path | Phase 6 §0 (server 3.227.1; SDK v5 needs server ≥ 4.59.0), §1.1, §1.3, §3.1, §3.6 |
| 0014 | In-house RAGAS-lite judge instead of the `ragas` library | Phase 6 §0 (ragas 0.4.4, about 13 to 15 calls per sample), §1.5 table, §3.2, §3.3 |
| 0015 | Gemma 4 31B (`gemma-4-31b-it`) as judge through the same Gemini key, in compat mode | Phase 6 §1.10, §3.4; PROGRESS §3a; README judge notes (180 s timeout, 4096 token cap) |
| 0016 | Latency: background warm-up of the local models, and retry-reason logging with split backoff (429 from 2 s, 5xx from 0.5 s, no timeout retries) | PROGRESS §6 latency profile; Phase 6 §1.6, §1.7, §3.7, §3.8 |
| 0017 | Offline test policy: no network, no real LLM and no model loading in tests; fakes for the LLM, Langfuse and the judge | AGENTS.md; `tests/agent_fakes.py`, `tests/langfuse_fakes.py`, `tests/judge_fakes.py`; Phase 6 §1.4 |

### 1.4 Diagrams (Mermaid, rendered by GitHub)

Diagram rules:

- Use only `flowchart` and `sequenceDiagram`, with no styling and no `click` directives.
- Node labels use plain ASCII words. Quote any label that contains `()`, `/`, `:` or `<>`.
- Every diagram sits directly under a heading and has one sentence after it that says what it omits.

**D1: System overview** (in `architecture.md` and `README.md`). A `flowchart LR` with three subgraphs:

- "Local Python processes":
  - Streamlit chat `scripts/chat.py` (127.0.0.1:8501);
  - FastAPI `warehouse_agent.api` (127.0.0.1:8000);
  - CLI `scripts/ask.py`;
  - the Agent (LangGraph);
  - SqlTool;
  - Retriever;
  - local models (e5 embedder, cross-encoder reranker; MPS/CPU);
  - DuckDB file `data/warehouse.duckdb`.
- "Docker (127.0.0.1 only)":
  - `vectordb` (Postgres 17 + pgvector);
  - the Langfuse stack (web, worker, postgres, clickhouse, redis, minio), drawn as one node with a note.
- "External": the Gemini API (free tier; answer model `gemini-3.5-flash-lite`, judge `gemma-4-31b-it`). Draw the Anthropic API as a dashed edge labelled "code path only, never called live".

Edges:

- Chat→API is HTTP `POST /ask`.
- API and CLI→Agent.
- Agent→SqlTool→DuckDB.
- Agent→Retriever→vectordb.
- Retriever→local models.
- Agent→Gemini, labelled "1–4 calls per question".
- Agent→Langfuse is dashed, labelled "optional, async".

**D2: Agent graph** (`architecture.md` §3). A `flowchart TD` that must match `build_graph()` exactly. Put a `%% agent-graph` comment as the first line inside the block, so the doc test can find it.

- Nodes: `START, plan, sql, retrieve, answer, check, finish, END`.
- Edge labels:
  - `plan→sql`: "route sql or both";
  - `plan→retrieve`: "route retrieval, or planner JSON invalid";
  - `plan→finish`: "route none, or planner LLM error";
  - `sql→retrieve`: "retrieval planned, or SQL not_answerable fallback";
  - `sql→answer`: "otherwise".

Under the diagram, add a node table with these columns: node, LLM calls (plan 1, sql 0–2, retrieve 0, answer 0–1, check 0, finish 0), what it does, failure behaviour, Langfuse span type (chain, tool, retriever, chain, guardrail, span). To build the edge list, T1 runs `uv run python -c "from warehouse_agent.agent.graph import build_graph; print(build_graph().get_graph().draw_mermaid())"`, which makes 0 LLM calls.

**D3: Request sequence for a `both` question** (`architecture.md` §3). A `sequenceDiagram` with these participants: User, Chat, API, Agent, Budget, Gemini, SqlTool, DuckDB, Retriever, pgvector, Tracer. Steps:

1. The API takes the lock.
2. The plan call goes through Budget (the budget checks the cap before sending).
3. SQL generation: `wrap(..., reserve=1)`, then the guard, then the DuckDB sandbox.
4. Retrieval with `bind_from_sql`: e5 query embedding, an HNSW search with filters, then the rerank.
5. Evidence is built with refs S1/K*/R*.
6. The answer call.
7. The deterministic check.
8. `AgentResult.to_dict()` goes back to the chat.
9. The Tracer enqueues spans; the export runs in a background thread.

**D4: Ingestion data flow** (`architecture.md` §7). A `flowchart LR`:

- `scripts/download_data.py` (about 43 MB) → `data/raw/` with 9 CSVs.
- `scripts/ingest.py --only warehouse` → `data/warehouse.duckdb`. Show the 9 tables with row counts from PROGRESS §4.
- `scripts/ingest.py --only vectors` takes reviews with text (42,429) and `docs/knowledge/*.md`, split at `##` (33 chunks: 9 + 11 + 13). They are embedded locally with e5 using the `passage: ` prefix into `vector(768)`, then stored in the Postgres `documents` table with an HNSW cosine index.
- Annotate that a `content_hash` (sha256) skips unchanged documents on re-runs.

**D5: Text-to-SQL pipeline** (`architecture.md` §4). A `flowchart TD`:

1. Question → prompt: the schema with row counts and category values, 2 pinned rule chunks, and the top `SQL_CONTEXT_CHUNKS` (4) knowledge chunks. If Postgres is down, use all chunks.
2. One LLM call returns JSON `{sql, notes}`.
3. The sqlglot guard checks for one statement, SELECT/WITH/set operations only, the table allowlist, denied functions, and a forced LIMIT. The AST is regenerated.
4. The SQL runs in a fresh read-only DuckDB connection with external access off, a memory limit, locked config, and an `interrupt()` timeout.
5. The result comes back as `SqlResult`.
6. On a validation or execution error, the error text (never rows) goes back for a repair. This happens at most `SQL_MAX_REPAIRS` (1) times.

**D6: Eval pipeline** (`results.md` §2). A `flowchart LR`:

- golden sets (`eval/*.jsonl`) → `eval_retrieval.py` (0 LLM calls), `eval_sql.py`, `eval_agent.py` (writes `eval/runs/<run>.jsonl`; pushes `eval_*` scores);
- `eval_ragas.py --from-log` reads the stored log; it never re-runs the agent;
- the Gemma judge, with a cache in `.cache/judge/`;
- `ragas_*` scores → Langfuse (with `--push-scores`).

Trust boundaries are a **table**, not a diagram: it is harder to get wrong and easier to check.

### 1.5 `docs/architecture.md` outline

1. **Scope.** One paragraph: what the system does, and that it runs on one machine with free tiers and local models.
2. **System overview.** D1, plus a component table with these columns: component; path; responsibility; runs where; LLM calls. Rows: `warehouse.py`, `vectorstore.py`, `embeddings.py`, `documents.py`, `retrieval/`, `sql/` (`guard.py`, `executor.py`, `context.py`, `tool.py`, `compare.py`), `llm.py`, `agent/` (each module, one line each), `judge/`, `api.py`, `scripts/*`, docker services.
3. **Request lifecycle.** D2, the node table, D3, and the calls-and-tokens-per-route table (moved from the README, with the Phase 4 §1.4 basis: no repair, about 2.6 calls on the assumed mix). Add the measured figure: 47 calls for 20 questions (2.35 mean, max 3).
4. **Text-to-SQL.** D5, the full guardrail list (moved from the README) and the repair rules.
5. **Retrieval.** Modes, RRF k=60, rerank top 50, filters, iterative index scan, `ef_search` 100, BM25 built in memory with `bm25.refresh()` after ingestion, and the limits of cross-lingual BM25.
6. **Evidence and citations.** Ref scheme S1/K1../R1.., the caps (20 rows, 80 chars per cell, 300 per review, 800 per knowledge chunk, 12,000 total), what `check_answer` does, and the number-matching rules (en/pt formats, ignored small ints and years). Note that the checks warn and do not block.
7. **Ingestion.** D4 and the table row counts.
8. **Trust boundaries and guardrails.** A table with these columns: boundary; untrusted input; control; residual risk. Rows:
   - user question → planner and SQL prompt (fenced in `<question>`, `AGENT_MAX_QUESTION_CHARS`);
   - LLM-written SQL → DuckDB (ADR-0008);
   - review text and cell values → answer prompt (fenced; the answer LLM has no tools; the worst case is a misleading text answer);
   - LLM answer → user (citations limited to real ids; unsupported numbers flagged);
   - data sent to Google's free tier (schema, docs, up to 20 rows, up to 8 reviews at 300 chars; Google may use free-tier prompts);
   - network exposure (all ports on 127.0.0.1);
   - secrets (`.env` git-ignored, `SecretStr`, public repo);
   - paid provider (`--allow-paid`);
   - Langfuse content (`TRACING_CAPTURE_CONTENT`, local only).
9. **Failure modes.** A table with these columns: situation; behaviour; LLM calls; status. Merge the Phase 4 §1.9 matrix with infrastructure failures:
   - Postgres down: retriever None; SQL knowledge falls back to all docs.
   - Langfuse down: the 0.5 s probe disables tracing with one warning.
   - Gemini 429: waits `retryDelay`; a used-up daily quota fails fast.
   - 5xx: backoff from 0.5 s. Read timeouts are not retried.
   - DuckDB locked by ingest: structured `execution` error.
   - Cold start: about 9.3 s, hidden by warm-up.
   - `Agent.ask` never raises.
10. **State and concurrency.** One worker, the API lock, the `Runtime` context per question, caller-owned history, the shared psycopg connection and the MPS models (not thread-safe).
11. **Observability.** The trace mapping table (Phase 6 §1.2, short form), tags, `trace id = run_id`, and the non-blocking guarantees.
12. **Configuration.** All settings live in `config.py` `Settings` and `.env.example`. A table of about 15 key settings with their defaults, all checked against `config.py`.
13. **Known limits.** Five to eight bullets, linked to `results.md` §10.

### 1.6 `docs/results.md` outline

1. **Summary.** One table, one row per evaluation, with these columns: eval; date; model(s); n; headline; live calls; source.
2. **Method common to all runs.**
   - Hardware: Apple M5, MPS.
   - All runs are single runs of nondeterministic models; ±1–2 cases is noise.
   - The golden sets were written by the plan author.
   - All dates are 2026-12-11.
   - D6.
   - Golden-set sizes: 25 + 8 retrieval, 20 SQL, 20 agent.
3. **Retrieval (Phase 2).** The 5-mode table, the reason for the default and the limits (moved verbatim from the README).
4. **Text-to-SQL (Phase 3).** Table; the q15 analysis; flash passed 4 of 4 before the quota ran out; limits.
5. **Agent (Phase 4).**
   - Route-only: 20/20, 20 calls, 28,084 / 2,597 tokens, 1.5 s median.
   - Smoke table.
   - Full run: 19/20, 47 calls, 9 transport retries, 59,110 / 5,330 tokens, 7.0 / 16.4 s.
   - a14 failure analysis: precision loss `1.34944e+07`, the `evidence.py` fix, and the replay that matched R$13,494,400.74 (6 calls plus 1 retry).
6. **Phase 6 traced re-run.** The comparison table; the exact path from 18/20 to 20/20 (see §0 item 6); retries by reason (`http_503` ×5, `http_429` ×1); max 58.2 s.
7. **Answer quality (RAGAS-lite).**
   - Means table and a per-case table from `ragas-p6-final.jsonl`.
   - Mean relevancy without a11, computed offline by T5.
   - a11 noncommittal analysis; a08 utilization of 0.903 (one evidence item judged not useful); recall n=13.
   - Judge accounting: 37 Gemma calls on day 1; the final run needed 5 new calls and had 27 cache hits.
   - Limits: 16 samples, fused faithfulness, one judge run. A different family reduces self-preference bias but does not remove it. The judge was not calibrated against human labels or the real `ragas`.
8. **Latency.** The profile (9.3 s cold; 160 ms / 15 ms warm search; 1.0–1.3 s per warm call; warm totals 2.6 s retrieval, 3.7 s both, 9.4 s SQL including 2 retries), the warm-up, and the median/p95 before and after (7.0/16.4 s → 5.0/12.2 s). Note the confounders: different runs, and retry luck.
9. **Live-call spend.** Only numbers that appear in the sources:
   - Phase 3: 20 calls.
   - Phase 4: 6 smoke, 20 route-only, 47 full, 6 replay calls plus 1 retry.
   - Phase 6: 55 flash-lite plus 37 Gemma on day 1.
   - Phase 5: 0 calls.
   - Dollar cost: $0, all on the free tier.

   Mark any missing figure as "not recorded". Do not estimate it.
10. **Failure analysis and known weaknesses.**
    - Observed failures: q15, a14, a04, a13, a11. For each: the symptom, the root cause, and whether it was fixed and how that was verified.
    - Structural limits:
      - no verifier call;
      - the number check is heuristic;
      - one SQL query per question;
      - a wrong `none` route is unrecoverable;
      - BM25 is weak across languages;
      - small eval sets labelled by the author;
      - the free-tier daily quota for flash-lite is unknown;
      - execution accuracy misses a right number reached for the wrong reason.
11. **Reproduce.** Commands, each with its live-call count, `--dry-run` first. State that `eval/runs/` is git-ignored (or link the committed snapshot if open question 4 is accepted).

### 1.7 README target structure (from 470 lines down to about 180)

1. Title and a 2-sentence pitch. Fix the "~100k" claim (§0 item 1). One honest status line.
2. **Example.** The labelled GMV example: question, answer with `[S1]`, and the SQL. Use text, not a screenshot. Take it from the chat example in `scripts/chat.py`, copied exactly.
3. **Results at a glance.** A 6-row table (retrieval MRR, SQL 19/20, agent route 20/20, agent 19/20 → 20/20 with footnote, RAGAS means, latency), linked to `docs/results.md`.
4. **How it works.** D1, five lines on the agent and a link to `docs/architecture.md`.
5. **Design decisions.** Five bullets linking the most important ADRs (0004, 0006, 0007, 0008, 0014), plus a link to the index.
6. **Stack.** Keep the table as is.
7. **Quick start.** Keep the setup block. Fix the Python version comment.
8. **Usage.** CLI `ask.py`, API + chat (two commands), enabling tracing. Three short subsections.
9. **Cost and limits.** Free tier, calls per question (1–4), Anthropic never live, data sent to Google. Four bullets.
10. **Evaluation.** One command block and a link.
11. **Docs.** An index of `docs/architecture.md`, `docs/decisions/`, `docs/results.md`, `docs/knowledge/`, `docs/plans/`, `docs/PROGRESS.md`, `AGENTS.md`.
12. **Project layout.** Keep it; add `judge/` and `docs/decisions/`.
13. **Contributing.** Keep it.
14. **Roadmap.** Tick Phase 7; add "Possible next steps" (fused plan+SQL, a ragas comparison on 2 samples, Langfuse datasets, Langfuse server v4 with SDK v5).

### 1.8 Doc lint test (`tests/test_docs.py`, offline, stdlib and existing dependencies only)

1. **Links.** Covers `README.md`, `AGENTS.md` and `docs/**/*.md`, but not `docs/plans/` (historical). Every relative Markdown link target must exist. Skip `http(s):`, `mailto:` and pure `#anchor` links. For `file.md#anchor`, check that the anchor matches a heading slug in GitHub style: lowercase, spaces to `-`, punctuation other than `-` and `_` removed.
2. **Mermaid.**
   - Every ```` ```mermaid ```` block's first non-comment line starts with `flowchart` or `sequenceDiagram`.
   - No tabs.
   - In flowcharts, the counts of `[`/`]` and `(`/`)` are balanced per line.
3. **Graph sync.** Find the block that contains `%% agent-graph`. Parse `A -->|label| B` and `A --> B` edges, mapping `START`/`END`. Assert that the set equals the edges of `build_graph().get_graph()` (`__start__`→`START`, `__end__`→`END`), ignoring labels.
4. **Setting names.** In the same doc set, take every backticked token matching `\b(LLM|SQL|AGENT|EVAL|LANGFUSE|TRACING|RETRIEVAL|RERANK|RERANKER|GEMINI|ANTHROPIC|EMBEDDING|API|VECTOR|PG|DUCKDB|RRF)_?[A-Z0-9_]*\b`. Each must be an upper-cased `Settings` field (`Settings.model_fields`), or appear in `.env.example`, or appear in `docker-compose.yml`. Allowlist: `LANGSMITH_TRACING`.
5. **CLI flags.** For each line inside fenced code blocks that matches `python scripts/(\w+)\.py`:
   - take the `--[a-z][a-z-]*` tokens that are not followed by `.`;
   - map `--no-X` to `--X` when the script uses `BooleanOptionalAction`;
   - assert the flag string appears in `scripts/<name>.py`.

Cost: no network and no model loading. `build_graph()` imports langgraph only.

## 2. Accuracy rules (all tasks)

1. **Sources of truth, in order:**
   1. the code (`config.py`, scripts, `graph.py`);
   2. the local eval logs in `eval/runs/` (read-only);
   3. `docs/PROGRESS.md`;
   4. `README.md`;
   5. `docs/plans/*`. Plans record intent and can be superseded, as with the judge model and the T10 status.
2. **Every number needs a source.** `results.md` has a Source column or a footnote on each table. ADRs list their sources in the header. `architecture.md` may state code defaults, with the setting name next to them.
3. **No live LLM calls.** No `ask.py`, no `eval_sql.py`/`eval_agent.py`/`eval_ragas.py` without `--dry-run`, and no API `/ask`. Allowed offline commands:
   - `uv run pytest -q`
   - `eval_sql.py --dry-run`, `eval_agent.py --dry-run`, `eval_ragas.py --from-log ... --dry-run` (reads the cache)
   - `build_graph().get_graph().draw_mermaid()`
   - Python reading `eval/runs/*.jsonl` and `agent/scoring.py` re-scoring a logged record
   - read-only DuckDB queries, only while ingest is not running
   - `git log`
4. **Do not re-run `eval_retrieval.py` to replace recorded numbers.** It is free, but it produces new numbers. Cite the Phase 2 numbers.
5. **No rounding drift.** Copy numbers as written in the source (0.879, not 0.88). A derived number (such as mean relevancy without a11) is marked "derived in Phase 7 from `<file>`", with the one-line computation.
6. **Unknowns stay unknown.** Examples: the flash-lite daily quota, and whether 429s count against it. Write "not recorded" or "unknown". Never estimate.
7. **No secrets or account IDs.** Docs must not contain key values, the WIF federation rule, the organisation or service-account IDs, the admin email, or Langfuse keys. The trace ids in logs are local and random; do not paste them into the docs anyway.
8. **Style.** Plain, specific, short sentences, active voice. No "robust", "seamless", "powerful" or "cutting-edge". Every section that makes a claim states its limit.

## 3. Tasks

Waves: **1** = T1–T6 in parallel · **2** = T7, T8 in parallel · **3** = T9 (lead).
Models: Sonnet for T1–T8, the lead (Opus) for T9. T6 could run on Haiku to save cost.

File ownership. No file is touched by two tasks in the same wave:

| Task | Writes |
|---|---|
| T1 | `docs/architecture.md` |
| T2 | `docs/decisions/README.md`, `0001`–`0005` |
| T3 | `docs/decisions/0006`–`0011` |
| T4 | `docs/decisions/0012`–`0017` |
| T5 | `docs/results.md` |
| T6 | `tests/test_docs.py` |
| T7 (wave 2) | fixes in `docs/architecture.md`, `docs/results.md`, `docs/decisions/*` |
| T8 (wave 2) | `README.md` |
| T9 (wave 3) | `docs/PROGRESS.md`, plus any last fixes |

All tasks get this brief: §2 accuracy rules, the §1.2 ADR template, the §1.4 diagram specs, the §0 inconsistency list, and the exact file names of all 17 ADRs (for cross-links). File names: `0001-duckdb-for-analytics.md`, `0002-local-multilingual-embeddings.md`, `0003-vector-plus-rerank-default.md`, `0004-own-llm-wrapper.md`, `0005-gemini-free-tier-default.md`, `0006-fixed-dag-not-react.md`, `0007-llm-call-budget.md`, `0008-sql-guard-and-sandbox.md`, `0009-deterministic-citation-checks.md`, `0010-bounded-fenced-evidence.md`, `0011-caller-owned-history.md`, `0012-single-process-api-localhost.md`, `0013-langfuse-sdk-v4-server-v3.md`, `0014-in-house-ragas-lite.md`, `0015-gemma-judge.md`, `0016-warmup-and-retry-logging.md`, `0017-offline-test-policy.md`.

### T1. `docs/architecture.md`

- **Sections:** §1.5 items 1–13; diagrams D1–D5.
- **Sources:**
  - PROGRESS §4 and §6;
  - the README sections Ingestion, Retrieval, Text-to-SQL, Agent, Browser chat and API, Tracing, Latency;
  - Phase 3 §1.3, §1.4, §3.2, §3.5; Phase 4 §1.3–§1.11, §3.3, §3.4, §3.10; Phase 6 §1.2, §1.3, §1.6;
  - code: `graph.py`, `api.py`, `config.py`, `docker-compose.yml`, `documents.py`/`vectorstore.py` (content hash).
- **Steps:**
  1. Generate the graph edges with `draw_mermaid()` (0 calls) and write D2 by hand from them, with the `%% agent-graph` marker.
  2. Check every default in the settings table against `config.py`.
- **Acceptance:**
  - 350–450 lines.
  - D2's edge set equals `build_graph()`.
  - Every setting name exists in `config.py`.
  - Links into `docs/decisions/` use the fixed file names.
  - Every section has at least one limit or residual risk.
  - No section only repeats the README; it adds the component or flow view.

### T2. ADR index and ADRs 0001–0005

- **Files:** `docs/decisions/README.md`, with the index table (number, title, phase, status) for all 17 ADRs, a 6-line "how to add an ADR" note and the template; then ADRs 0001–0005.
- **Sources:** per §1.3.
- **ADR-0001** must carry the "retroactive" note. Facts that can be cited:
  - read-only analytics over 9 CSV tables with about 1.6M rows in total (sum the PROGRESS counts and show the sum);
  - the file-based, in-process DuckDB load takes about 2 s;
  - the sandbox settings exist (`enable_external_access=false`, locked config, `interrupt()`);
  - the file lock against ingest;
  - Postgres already runs for pgvector.

  Do not claim benchmarks that were never run.
- **ADR-0005** consequences: the 20 requests/day limit on `gemini-3.5-flash` forced the switch to the lite model; data goes to Google; the flash-lite quota is unknown; `--allow-paid` guards both scripts.
- **Acceptance:**
  - Each ADR follows the template.
  - Each has at least 2 options and at least 1 negative consequence.
  - Every number has a source.
  - The index links resolve.

### T3. ADRs 0006–0011

- **Sources:** per §1.3.
- **Required content:**
  - **0006:** the ReAct call math (3–5 calls, unbounded) against 1–3 calls for the DAG; the reasons to use LangGraph at all (Phase 4 §1.1 point 4); the cost (the dependency list); "LangGraph lives only in `agent/graph.py`".
  - **0007:** the cap table for caps 1–4 (Phase 4 §1.4); the fused-call option (about 1.9 calls on average, plus about 2k tokens in every planner prompt); the measured mean of 2.35.
  - **0008:** both layers, and why both are needed (PRAGMA and `duckdb_settings()` are blocked only by the parser); residual risk is valid but wrong SQL; the q15 and a04 examples.
  - **0009:** why warn instead of block (blocking costs a retry call); a14 shows the number check passed a wrong answer because it also contained a matching rounded figure. Verify this against PROGRESS: "passed because it also provided a matching rounded amount".
  - **0010:** the caps; data sent to Google.
  - **0011:** history size (3 turns, up to about 300 tokens); `InMemorySaver` can be added later.
- **Acceptance:** as T2.

### T4. ADRs 0012–0017

- **Sources:** per §1.3.
- **Required content:**
  - **0013:** the version facts (server 3.227.1; SDK v5 needs ≥ 4.59.0; SDK v4 needs ≥ 3.63.0); the rejected options (SDK v3, a server upgrade); the dynamic-tags caveat and its result as recorded in Phase 6 T12 (check PROGRESS; if not recorded, say "not recorded"); "Revisit when".
  - **0014:** the comparison table (2 calls against about 13 to 15 per sample; 32 against about 210 to 240 calls in total; the dependency list); the fidelity cost (fused faithfulness).
  - **0015:**
    - why Gemma: a different model family, and a separate quota;
    - the rejected options: the same model (self-bias) and `gemini-3.5-flash` (20 requests/day);
    - compat mode: no system prompt and no schema, tolerant JSON parsing;
    - the 180 s timeout and the 4096 token cap, and why: 2048 truncated the output on 9 contexts.
  - **0016:** the profile numbers, background against blocking warm-up (about 9 s readiness delay), the retry bases, and no timeout retries (a retry doubles a 60 s wait and may spend quota twice).
  - **0017:** the rule, the fakes, the offline real-SDK Langfuse export test, and the test count (629, from PROGRESS). Negative: live behaviour is checked only by manual, budgeted runs.
- **Acceptance:** as T2.

### T5. `docs/results.md`

- **Sections:** §1.6 items 1–11 and D6.
- **Sources:**
  - README evaluation sections, Latency;
  - PROGRESS §3, §3a, §5, §6 and the session log;
  - Phase 6 §4;
  - local logs `eval/runs/p6-subset.jsonl`, `p6-rest.jsonl`, `p6-fix-a04.jsonl`, `ragas-p6-final.jsonl`.
- **Offline derivations** (0 calls). Show each computation in a footnote:
  - per-case RAGAS table, and mean relevancy without a11;
  - per-case pass/fail and route for the p6 runs, from `score` in the logs;
  - how a13 reaches "pass": re-score the logged a13 result with the current `agent/scoring.py` and record whether it passes;
  - re-check that the p6 logs give median/p95 latency of 5.0/12.2 s. If they do not match, report the mismatch to the lead and do not overwrite the number.
- **Acceptance:**
  - Every table has a Source column or footnote.
  - The 18 → 20/20 path is stated exactly.
  - Every failure has a symptom, a cause and a fix-and-verification entry.
  - The "Live-call spend" section has no estimates.
  - Limits are stated per eval.

### T6. `tests/test_docs.py`

- **Content:** the 5 checks in §1.8. Parametrise per file, so failures name the file and line. Exclude `docs/plans/` and `docs/knowledge/` from the link and setting checks. If `docs/architecture.md` does not exist yet, skip the graph-sync test with `pytest.skip`, so wave 1 can run before T1 lands.
- **Acceptance:**
  - `uv run pytest -q tests/test_docs.py` passes on the current README and AGENTS.
  - Planted mistakes are caught. Run these checks in a scratch copy outside the repo, or by hand, and revert them:
    - a broken link;
    - a wrong setting name, e.g. `AGENT_MAX_CALLS`;
    - a wrong flag, e.g. `--maxcalls`;
    - an edge missing from a fake agent-graph block.
  - Runtime under 3 s.
  - No network.

### T7. Cross-check every number and name (wave 2, after T1–T5)

- **Scope:** `docs/architecture.md`, `docs/results.md`, `docs/decisions/*.md`.
- **Steps:**
  1. **Numbers.** Extract every numeric token with `grep -noE '[0-9][0-9.,]*%?'` and build a checklist. For each number, find it in a named source, or re-derive it offline. Fix the doc or flag the number. Pay special attention to:
     - table row counts (PROGRESS §4);
     - token counts (28,084 / 2,597; 59,110 / 5,330; 41,511 / 2,345);
     - latencies (7.0/16.4, 5.0/12.2, 2.4/13.5, 9.3 s, 160 ms, 207 ms);
     - call counts (20, 47, 55, 37, 92, 5 + 27 cache hits);
     - the RAGAS means.
  2. **Names.** Check every backticked file path (`test -e`), setting (`config.py`), CLI flag (the script source), function or class name (`grep -rn "def NAME\|class NAME" src scripts`), error kind and retry reason (`llm.py`), Langfuse tag, score name and span type (`agent/langfuse_tracer.py`).
  3. **Consistency.** The same fact must have the same value in architecture, results and ADRs. Confirm that each §0 inconsistency is resolved in the new docs.
  4. **Secrets scan.** `grep -nE 'sk-|pk-lf|AIza|@[a-z0-9-]+\.(com|org)|[0-9a-f]{32}' docs/architecture.md docs/results.md docs/decisions` must find no matches. Pure 32-char hex trace ids are not allowed in the docs.
  5. Run `uv run pytest -q tests/test_docs.py`.
- **Output:** fixes applied in place, plus a report to the lead: a table of the numbers checked (count), the corrections made, and the items it could not verify.
- **Acceptance:** 0 unverified numbers, or each one is explicitly listed for the lead; the doc tests are green.

### T8. Slim the README (wave 2, after T1–T5)

- **Structure:** §1.7.
- **Moved-to checklist:**
  1. List every fact in the current README by section. Check that each one is in the new README or in a named new doc (`grep -n` the key number or phrase in the target). Add anything missing to the README, not to other docs, because T7 owns those.
  2. Include the checklist in the hand-off report.
- **Fixes:** the reviews count, the Python version, and the Plan→Finish label (if the README keeps a graph; prefer D1 only, plus a link).
- **Acceptance:**
  - 170–200 lines.
  - Every number in the README also appears identically in `docs/results.md` or `docs/architecture.md`.
  - All links resolve.
  - The doc tests are green.
  - The quick-start block is unchanged except for the Python comment.

### T9. Lead integration (wave 3, sequential)

1. Read all new docs end to end for tone, duplication and honest limits. Cut any marketing words.
2. Review T7's unverified list and T8's moved-to checklist. Resolve each item.
3. Run `uv run pytest -q`. The full suite must be green; record the new test count.
4. Run `git diff --stat`. Confirm that only the intended files changed, and that `docs/knowledge/` and `docs/plans/phase2–6` are untouched.
5. Run `git status --short`. Confirm that `.env` and `eval/runs/` are not staged.
6. Update `docs/PROGRESS.md`:
   - Phase 7 row and a §3b "Phase 7 detail" task table;
   - fix the stale entries (§0 item 3), marking them "superseded" rather than deleting history;
   - §7 next steps (optional experiments only);
   - a session-log entry.
7. Ask the user before committing. Draft the commit message `Phase 7: architecture, decisions and results docs` with the co-author line for the model that wrote it.
8. After the user pushes, ask the user to open `docs/architecture.md` on GitHub and confirm that all mermaid diagrams render. GitHub renders mermaid in the browser; there is no offline renderer in the repo.

## 4. Risks

- **ADR rationale invented after the fact.** Mitigation: the retroactive label, and the "options and reasons only from sources" rule.
- **Numbers drift between README, results and architecture.** Mitigation: T7, plus T8's rule that every README number appears identically in a new doc.
- **Mermaid syntax that GitHub rejects.** Mitigation: a restricted syntax subset, quoted labels, the lint test and a manual check after the push.
- **Stale docs after future changes.** Mitigation: the graph-sync, setting-name and flag checks in `tests/test_docs.py` fail when the code changes.
- **Subagents rewriting `docs/knowledge/`.** That would change the embeddings and eval results. Mitigation: it is explicitly out of scope, and T9 checks the diff.

## 5. Open questions for the user (with recommendations)

1. **Slim the README, or keep it long?**
   - Recommendation: slim it to about 180 lines (§1.7). Readers skimming the repo need the pitch, the results and the diagram near the top. The detail moves to architecture and results with nothing lost (T8's checklist).
2. **ADR format and granularity.**
   - Recommendation: 17 small MADR-style files in `docs/decisions/`, plus an index. They are linkable from the README and the code reviews.
   - Alternative: one `docs/decisions.md` with 17 sections. That is fewer files, but harder to link and to supersede one at a time.
3. **Screenshots.**
   - (a) **Chat UI:** possible at 0 LLM calls, because the labelled GMV example loads offline. A headless Chromium against Streamlit can take it, as Phase 5 did. The lead can do this, or you can take it yourself.
   - (b) **Langfuse trace:** it needs a login to the local Langfuse, so you are best placed to take it from an existing Phase 6 trace.
   - Recommendation: both, saved to `docs/assets/` as PNG or WebP at about 300 KB or less. The docs must read fine without them. They are optional, and no task blocks on them.
4. **Commit a curated snapshot of the eval logs?**
   - `eval/runs/` is git-ignored, so readers cannot check the per-case results.
   - Recommendation: commit `eval/results/phase6/{p6-subset,p6-rest,p6-fix-a04,ragas-p6-final}.jsonl` (about 184 KB) after a secret scan. They hold public Kaggle review text, answers and local random trace ids, and no keys.
   - Alternative: keep the logs local, and `results.md` keeps only per-case tables.
5. **Langfuse server v4 upgrade with SDK v5.** Phase 6 deferred this to "revisit in Phase 7".
   - Recommendation: do not upgrade. Record it in ADR-0013 under "Revisit when" (for example, when a needed feature needs server ≥ 4.59).
6. **License.** The repo is public with no `LICENSE`, so by default no one may reuse the code.
   - Recommendation: add MIT (or Apache-2.0) as a one-file change in T9. Data stays under Olist's CC BY-NC-SA 4.0 on Kaggle; the README should note that the data is not redistributed. This needs your choice.
7. **Optional experiments** (fused plan+SQL, a real `ragas` comparison on 2 samples at about 28 calls, Langfuse datasets).
   - Recommendation: not in Phase 7, which is zero-cost docs. List them as possible next steps in the README and in `results.md`.
8. **CI.** A GitHub Actions job that runs `uv run pytest -q` would add a badge and enforce the doc lint.
   - Recommendation: optional. Run it only if the suite passes without Postgres or DuckDB data. Check first with a fresh-clone test run, which is offline. Otherwise skip it.
9. **Cleaning up PROGRESS.md.**
   - Recommendation: fix the stale rows and headings (§0 item 3) and mark the resolved open questions. Keep all history and the session log.

### Critical Files for Implementation

- README.md
- docs/PROGRESS.md
- src/warehouse_agent/agent/graph.py
- src/warehouse_agent/config.py
- docs/plans/phase6-observability-eval.md (and phase3/phase4 plans for ADR sources)
- eval/runs/ragas-p6-final.jsonl, p6-rest.jsonl (local only, git-ignored; source for the results derivations)

## 6. User decisions (2026-12-11)

| Q | Decision |
|---|---|
| 1 README | Slim it to about 180 lines (§1.7). |
| 2 ADR format | 17 MADR files in `docs/decisions/` (the plan's default). |
| 3 Screenshots | **Both.** The lead takes the chat UI screenshot with headless Chromium, using the offline GMV example (0 LLM calls), as `docs/assets/chat.webp` (or `.png`) at about 300 KB or less. The user supplies the Langfuse trace screenshot as `docs/assets/langfuse-trace.*`. The docs must read fine without either; reference them with a plain relative image link. |
| 4 Eval logs | **Commit a snapshot.** The lead copied `p6-subset`, `p6-rest`, `p6-fix-a04` and `ragas-p6-final` to `eval/results/phase6/` (136 KB). A secret, email and local-path scan was clean. `docs/results.md` links these files and uses them as the source for the per-case tables. |
| 5 Langfuse v5 | No upgrade. Recorded in ADR-0013 under "Revisit when". |
| 6 License | **No license.** All rights are reserved. Do not add a `LICENSE` file. The README states that the Olist data is not redistributed and that it carries its own Kaggle license, CC BY-NC-SA 4.0. |
| 7 Experiments | Not in Phase 7. Listed as possible next steps. |
| 8 CI | **Yes, if feasible.** Lead task in T9: a `.github/workflows/tests.yml` that runs `uv sync` and `uv run pytest -q` on push, plus a README badge. First confirm, in a fresh clone (offline, no Postgres, no `data/`), that the suite passes or that the tests needing Postgres or data skip cleanly. If they do not, report this to the user and do not add CI. The workflow needs no secrets. |
| 9 PROGRESS | Fix the stale entries and keep the history. |
