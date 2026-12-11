# Ask the Data Warehouse

A chat assistant that answers business questions about a Brazilian e-commerce marketplace
(the [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)). It
combines **text-to-SQL** over structured tables with **retrieval-augmented generation (RAG)**
over ~100k free-text customer reviews and a set of metric definitions, and it cites its sources.

> Status: the warehouse agent is available through the CLI, local API and browser chat.

## Stack

| Concern         | Choice                                                        |
|-----------------|---------------------------------------------------------------|
| Structured data | DuckDB                                                        |
| Vector store    | Postgres 17 + pgvector                                        |
| Embeddings      | multilingual-e5-base via sentence-transformers (local)        |
| Retrieval       | pgvector + BM25 (bm25s), RRF fusion, local cross-encoder reranker |
| SQL safety      | sqlglot validation + read-only, sandboxed DuckDB connection   |
| LLM             | Gemini (free tier) by default; Claude optional (`LLM_PROVIDER`) |
| Agent           | LangGraph                                                     |
| API / UI        | FastAPI + Streamlit                                           |
| Observability   | Langfuse v3 server (self-hosted) + Python SDK v4 (OpenTelemetry) |
| Evaluation      | Golden question sets + RAGAS-style judge (Gemma 4 31B)        |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a Docker runtime (OrbStack, Docker Desktop or Colima).

```bash
cp .env.example .env
# LLM: set GEMINI_API_KEY (free, from https://aistudio.google.com/apikey), or set
# LLM_PROVIDER=anthropic and use Anthropic Workload Identity Federation or an API key.
# Generate the three Langfuse secrets with: openssl rand -hex 32
uv sync                                  # installs Python 3.11+ and dependencies
uv run python scripts/download_data.py   # ~43 MB download, no Kaggle account needed
docker compose up -d                     # Postgres+pgvector, Langfuse
uv run python scripts/check_services.py  # verifies everything is wired up
uv run python scripts/ingest.py          # CSVs to DuckDB, reviews and docs to pgvector
uv run pytest
```

Langfuse UI: http://localhost:3000 (log in with `LANGFUSE_ADMIN_EMAIL` / `LANGFUSE_ADMIN_PASSWORD`).

## Ingestion

`scripts/ingest.py` does two things, and is safe to re-run:

1. Loads the 9 CSVs into `data/warehouse.duckdb` (about 2 seconds), one table each:
   `orders`, `order_items`, `order_payments`, `order_reviews`, `customers`, `sellers`,
   `products`, `category_translation`, `geolocation`.
2. Embeds documents into the Postgres `documents` table with
   [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base), which runs
   locally (Apple GPU via MPS when available) and costs nothing per call:
   - about 42,400 reviews that have real text (Portuguese; English questions still match them);
   - the markdown files in `docs/knowledge/`, split at `##` headings.

   Only new or changed documents are embedded on later runs. The first run downloads the
   model (about 1.1 GB) into `~/.cache/huggingface`.

Options: `--only warehouse`, `--only vectors`, `--limit N` (trial run with N reviews).

## Retrieval

`Retriever` (in `src/warehouse_agent/retrieval/`) searches the reviews and knowledge docs in
one of three modes, with optional reranking:

- `vector`: pgvector cosine search on the e5 embeddings. This is the default.
- `bm25`: keyword search with [bm25s](https://github.com/xhluca/bm25s), Portuguese stemming
  and accent stripping. Reviews and knowledge docs get separate indexes.
- `hybrid`: vector and BM25 lists fused with reciprocal rank fusion (RRF, k=60).

Pick a mode per call with `mode=...`, or set the default with `RETRIEVAL_MODE`.

Filters: source (`review` or `knowledge`), review score range, product category, customer
state and review date range. Filtered vector queries use pgvector's iterative index scan, so
a selective filter still returns a full result list.

BM25 indexes are built in memory on first use (about 0.6 s for the 42k reviews on this
machine) and are not cached on disk. Call `retriever.bm25.refresh()` after re-ingestion.
BM25 barely matches English questions to Portuguese reviews: it only hits on shared words
such as cognates. It earns its keep on the knowledge docs (English) and on Portuguese
keywords.

Reranking rescores the top 50 candidates with a local cross-encoder
(`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, about 470 MB, downloaded on first use). To use
another model, set `RERANKER_MODEL`, for example `BAAI/bge-reranker-v2-m3` (stronger, but
about 2.3 GB and slower). Turn reranking off with `RERANK_ENABLED=false` or `rerank=False`.

```python
from warehouse_agent.retrieval import Filters, Retriever

retriever = Retriever.from_settings()
hits = retriever.search(
    "product arrived broken", k=5, filters=Filters(source="review", max_score=2, category="bed_bath_table")
)
for hit in hits:
    print(hit.citation(), hit.score, hit.content[:80])
```

### Evaluation

```bash
uv run python scripts/eval_retrieval.py            # all five configurations
uv run python scripts/eval_retrieval.py --show 3   # also print the top 3 review hits per query
```

The eval uses 25 knowledge questions with labelled sections (`eval/retrieval_knowledge.jsonl`)
and 8 review proxy queries (`eval/retrieval_reviews.jsonl`). Review proxies are the share of
the top 10 whose review score matches the expected sentiment (random baseline 26% to 66%
depending on the query) and the share containing an expected Portuguese keyword. Latency is
measured after warm-up, per query. Hardware: Apple M5, MPS.

| Mode          | Knowledge hit@1 | hit@5 | MRR@10 | Review score agreement@10 | Review keyword@10 | Median latency (ms) | p95 latency (ms) |
|---------------|-----------------|-------|--------|---------------------------|-------------------|---------------------|------------------|
| vector        | 0.88            | 1.00  | 0.923  | 95.0%                     | 78.8%             | 15                  | 122              |
| bm25          | 0.72            | 0.96  | 0.828  | 58.8%                     | 21.7%             | 0                   | 10               |
| hybrid        | 0.88            | 1.00  | 0.940  | 76.2%                     | 56.2%             | 18                  | 40               |
| vector+rerank | 0.88            | 1.00  | 0.927  | 95.0%                     | 86.2%             | 207                 | 234              |
| hybrid+rerank | 0.88            | 1.00  | 0.927  | 93.8%                     | 82.5%             | 204                 | 217              |

Why the default is vector + rerank: fusing BM25 into the review results pulls in weak lexical
matches, so hybrid drops review score agreement from 95.0% to 76.2% and keyword presence from
78.8% to 56.2%. On the knowledge docs the modes are within noise (MRR 0.923 for vector against
0.940 for hybrid, a gap of under one question out of 25). Reranking adds about 190 ms but is best
or tied on every review metric, and the median stays well under 500 ms.

Limits: the knowledge corpus is only 33 chunks, the labels were written by the doc author,
and the review metrics are proxies, not relevance judgements. Treat small gaps as noise.

## Text-to-SQL

A question goes to one LLM call that returns JSON `{sql, notes}`. The SQL then passes a static
guard and runs in a sandboxed DuckDB connection. If validation or execution fails, the error
(never the result rows) goes back to the model for at most `SQL_MAX_REPAIRS` repair calls
(default 1). The model sees the schema with row counts and known category values, two pinned
rule chunks from the metric docs, and the top 4 knowledge chunks from the retriever. If
Postgres is down, it falls back to all knowledge chunks.

Guardrails:

- one statement only; `SELECT`, `WITH` or set operations only;
- DDL, DML, `PRAGMA`, `SET`, `ATTACH`, `COPY`, `EXPORT`, `INSTALL`, `LOAD` and `CALL` rejected;
- `FROM` and `JOIN` only on the 9 warehouse tables or CTEs, with no table functions or file paths;
- file, network and metadata functions denied (`read_*`, `glob`, `getenv`, `duckdb_*`, ...);
- `LIMIT` forced to at most `SQL_MAX_ROWS`, with truncation reported;
- the SQL that runs is the validated AST regenerated by sqlglot, so the guard and DuckDB never
  disagree about what the query is;
- execution on a fresh read-only connection with `enable_external_access=false`, no extension
  auto-install or auto-load, no Python replacement scans, a memory limit and the configuration
  locked;
- a timeout via `interrupt()` after `SQL_TIMEOUT_SECONDS`;
- every failure comes back as a structured result, never an exception.

LLM cost: the Gemini free tier by default (`gemini-3.5-flash-lite`). A question normally takes
1 call, at most `1 + SQL_MAX_REPAIRS`, and about 2k input tokens. On a 429 the client waits for
Gemini's `retryDelay`; a used-up daily quota fails fast instead of retrying. The free tier of
`gemini-3.5-flash` allows only 20 requests per day per model, which is too few for this app, so
the default is the lite model.

```python
from warehouse_agent.sql import ask_sql, run_sql

r = ask_sql("What is the late delivery rate by customer state?")
print(r.sql, r.columns, r.rows[:5], r.citation(), r.notes)

r = run_sql("SELECT payment_type, count(*) FROM order_payments GROUP BY 1")  # no LLM
```

### Evaluation

```bash
uv run python scripts/eval_sql.py --dry-run     # reference SQL only, no LLM calls
uv run python scripts/eval_sql.py --show-sql    # live run: 20 questions, at most 40 LLM calls
uv run python scripts/eval_sql.py --ids q07,q12 # a subset
```

`eval/sql_golden.jsonl` holds 20 questions with reference SQL. Execution accuracy compares the
result sets: column names and order are ignored, extra columns are allowed, numbers match within
a relative tolerance of 1e-4 (a percent scale is accepted for rates), row order counts only for
ranking and trend questions, and 3 ranking or trend questions compare key columns only.

Results on 2026-12-11 (`SQL_KNOWLEDGE=retriever`, `SQL_MAX_REPAIRS=1`, 20 LLM calls made,
41,511 input and 2,345 output tokens):

| Provider / model | Questions | Execution accuracy | Mean attempts | LLM calls | 429 retries | Median latency (s) | p95 latency (s) |
|---|---|---|---|---|---|---|---|
| gemini / gemini-3.5-flash-lite | 20 | 19/20 (95%) | 1.00 | 20 | 10 | 2.4 | 13.5 |

The one failure (q15, average credit card installments) excluded canceled and unavailable
orders, which the reference does not. That is a defensible reading, not a broken query. An
earlier run on `gemini-3.5-flash` passed 4 of 4 before it hit the free daily quota.

Limits: the 20 questions were written by the plan author; one run of a nondeterministic model
means ±1 to 2 questions is noise; and execution accuracy does not catch a right number reached
for the wrong reason.

## Agent

The LangGraph planner chooses how to answer each question.

```mermaid
flowchart LR
    Plan -->|sql or both| SQL
    Plan -->|retrieval| Retrieve
    Plan -->|none or planner failure| Finish
    SQL -->|both or retrieval fallback| Retrieve
    SQL -->|sql| Answer
    Retrieve --> Answer
    Answer --> Check
    Check --> Finish
```

The SQL route answers quantitative questions from DuckDB. The retrieval route searches
customer reviews and metric documentation. The combined route runs SQL first and can use
its result to filter reviews. The `none` route handles off-topic questions, requests outside
the dataset, and questions that need clarification.

| Route | Typical calls | Maximum calls at defaults | Estimated input tokens | Estimated output tokens |
|---|---:|---:|---:|---:|
| `none` | 1 | 1 | 1.6k | 150 |
| `retrieval` | 2 | 2 | 4.1k | 550 |
| `sql` | 3 | 4 | 5.1k | 570 |
| `both` | 3 | 4 | 6.7k | 720 |

Estimates assume no SQL repair. A repair adds about 2.2k input tokens. The default
`AGENT_MAX_LLM_CALLS=4` reserves one call for answer generation. Transport retries
are reported separately.

Answers cite SQL as `[S1]`, knowledge chunks as `[K1]`, and reviews as `[R1]`, with
numbered references for additional chunks and reviews. The checker removes unknown
references and flags unsupported numbers. By default, the answer prompt sees up to
20 SQL rows, 80 characters per cell, 300 text characters per review, and 800 characters
per knowledge chunk, with a 12,000-character evidence cap.

The caller supplies conversation history. The planner uses the last three turns by
default to resolve follow-ups. If answer generation fails or runs out of budget, the
agent can return a partial answer from available evidence. With no evidence, it returns
a structured error or an unanswerable result depending on whether a tool failed.

```python
from warehouse_agent.agent import Turn, ask

first = ask("What is the late delivery rate?")
follow_up = ask("How does that vary by state?", history=[Turn(first.question, first.answer)])
print(follow_up.answer)
print(follow_up.citations)
```

### Evaluation

```bash
uv run python scripts/eval_agent.py --dry-run
uv run python scripts/eval_agent.py --route-only --delay 4
uv run python scripts/eval_agent.py --max-calls 60 --delay 5
```

The dry run makes zero model calls. On the 20-question
[golden set](eval/agent_golden.jsonl), Gemini Flash-Lite produced an acceptable route and
matched the preferred route on all 20 questions. The routing run used 20 calls, 28,084
input tokens, and 2,597 output tokens, with a median latency of 1.5 seconds.

| Smoke question | Route | Calls | Latency | Result |
|---|---|---:|---:|---|
| Late delivery rate | SQL | 3 | 15.5 s | 6.77% with SQL citation |
| Late-delivery complaints | Retrieval | 2 | 11.6 s | Eight review citations |
| Weather | None | 1 | 1.4 s | Off-topic reply |

Routing scores measure tool selection. The smoke run covers three questions, and
the golden set uses expected answers and citation checks to spot regressions.

The full evaluation on 2026-12-11 used `gemini-3.5-flash-lite`.

| Metric | Result |
|---|---:|
| Questions passed | 19/20 (95%) |
| Accepted and preferred routes | 20/20 each (100%) |
| LLM calls | 47 (2.35 mean, 3 max per question) |
| Input / output tokens | 59,110 / 5,330 |
| Unknown reference / uncited rates | 0% / 0% |
| Median / p95 latency | 7.0 s / 16.4 s |

The total GMV question (`a14`) failed the numeric check against the expected
13,494,400.74. A subsequent logged replay exposed precision loss in the SQL evidence:
the model saw `1.34944e+07`. After preserving float precision in the evidence, a
single-case replay returned R$13,494,400.74. The table reports the original full run.

To inspect a case, append `--ids a14 --log /tmp/agent-eval.jsonl` to the full-eval
command. Each JSON line records the expected values, score, generated SQL, raw rows,
evidence text, and answer for one completed case.

### Phase 6 re-run and answer quality

On 2026-12-11 the golden set was re-run with tracing on: 3 questions in `p6-subset` and 17 in
`p6-rest`. It covered every question with warm-up excluded, using `gemini-3.5-flash-lite`.

| Metric | Phase 4 | Phase 6 |
|---|---:|---:|
| Questions passed | 19/20 | 18/20, then 20/20 after two fixes (below) |
| LLM calls | 47 | 47 |
| Median latency | 7.0 s | 5.0 s |
| p95 latency | 16.4 s | 12.2 s (max 58.2 s: one 429 rate-limit wait) |
| Retries by reason | not recorded | `http_503` ×5, `http_429` ×1 |

The two failures, and their fixes:
- **a04:** the model filtered with `<= '2017-12-31'` on a timestamp and lost the orders placed
  on 31 December after midnight. The SQL rules now require half-open date ranges, and the
  re-run passed.
- **a13:** the English answer quoted Portuguese reviews, which tripped the language check. The
  check now ignores quoted text.

**Answer quality (RAGAS-style).** `scripts/eval_ragas.py` scores the answers and evidence stored
in an eval log, so it never re-runs the agent. It uses the RAGAS metric definitions with an
in-house judge: `ragas` would need about 13 judge calls per question and LangChain, while this
needs 2 calls.

| Metric | What it measures | Mean | n |
|---|---|---:|---:|
| Faithfulness | Share of the answer's claims that the evidence supports | 1.000 | 16 |
| Answer relevancy | Cosine similarity (local e5) between the question and questions the judge generates from the answer | 0.879 | 16 |
| Context utilization | Precision of the evidence the answer used, in the order it was given | 0.994 | 16 |
| Context recall | Share of the reference answer's claims found in the evidence | 1.000 | 13 |

```bash
uv run python scripts/eval_agent.py --run-name my-run --tracing langfuse   # writes eval/runs/my-run.jsonl
uv run python scripts/eval_ragas.py --from-log eval/runs/my-run.jsonl --dry-run
uv run python scripts/eval_ragas.py --from-log eval/runs/my-run.jsonl --push-scores
```

How the judge works:
- **Model:** `gemma-4-31b-it`, called through the Gemini API with the same key. Gemma is a
  different model family from the answer model, which reduces self-preference bias.
- **Gemma compat mode:** Gemma takes no system prompt and no JSON schema there. The judge puts
  the instructions inside the prompt and parses the JSON from the reply text.
- **Cost:** 2 calls per question. Results are cached in `.cache/judge/`, so re-runs and resumes
  cost nothing. The final run needed 5 new calls and had 27 cache hits.
- **Langfuse:** `--push-scores` attaches the `ragas_*` scores to each question's trace.
  `eval_agent` attaches `eval_passed` and the `*_ok` checks.
- **Skipped questions:** off-topic and unanswerable questions have no evidence, so 16 of 20
  questions qualify. Recall needs a reference answer, and 13 cases have one.

Limits:
- 16 samples is a small set.
- Faithfulness extracts and verifies claims in one call, where RAGAS uses two.
- The judge is a single LLM run.
- a11 scores 0 on relevancy because its answer says the docs give no reason. RAGAS treats such
  an answer as noncommittal.
- Gemma can take over 60 s per call. The judge has its own `EVAL_JUDGE_TIMEOUT_SECONDS=180`,
  and its output cap is `EVAL_JUDGE_MAX_TOKENS=4096`; at 2048, the output was cut off on a
  question with 9 contexts.

## Browser chat and API

After setup and ingestion, start the API and UI in separate terminals from the repo root.

```bash
uv run uvicorn warehouse_agent.api:app --host 127.0.0.1 --port 8000 --workers 1
```

```bash
uv run streamlit run scripts/chat.py --server.address 127.0.0.1 --server.port 8501
```

Open [the chat](http://127.0.0.1:8501) to explore the labeled GMV example, ask a
follow-up, or start a new chat. The example loads locally without a model call.
The Sources panel shows the selected answer's SQL and cited evidence, and stacks
below the conversation on smaller screens.
The UI keeps conversation history in the Streamlit session and sends recent turns
with follow-ups. Set `API_BASE_URL` and `API_TIMEOUT_SECONDS` in `.env` to change
the UI's connection settings.

The API initializes the agent on the first question and handles one question at
a time so requests can safely share the retriever and local models. Opening the UI
or checking `GET /health` uses zero LLM calls. Submitting a question can use up
to four calls by default, plus transport retries.

`POST /ask` accepts JSON such as
`{"question":"What is GMV?","history":[]}`. Each history item has a `question` and
an `answer`. The response includes the answer, status, citations, evidence, SQL
result when available, and model usage. See the [local API docs](http://127.0.0.1:8000/docs).

## Tracing (Langfuse)

Every question can be traced to the self-hosted Langfuse at http://localhost:3000.

```bash
docker compose up -d                      # Postgres + Langfuse
# in .env: TRACING=langfuse (the code default is none)
uv run python scripts/ask.py "What is the late delivery rate?" --tracing langfuse
```

`ask.py` prints a link to the trace. A trace has:

- **Trace:** one per question. The trace id is the agent's `run_id`, so scores can be attached
  later from a stored eval log.
- **Spans:** one per step (`plan`, `sql`, `retrieve`, `answer`, `check`, `finish`), typed as
  chain, tool, retriever and guardrail. Each span carries a `detail` field: the plan, the SQL
  text and row count, the retrieval queries and citations, and the check results.
- **Generations:** one per LLM call, with the model, token usage, latency, and the retry count,
  reasons and wait time.
- **Tags:** `agent`, plus `cli`, `api` or `eval`, plus `route:<route>` and `status:<status>`.
  Eval runs also add `case:<id>`, and the run name is the session.

Tracing never slows down or breaks an answer:
- A 0.5 s probe runs at startup. If Langfuse is down, tracing turns off with one warning.
- Spans are exported in the background, and flush and shutdown are bounded.
- Every tracer error is swallowed and logged.
- With Langfuse stopped, an answer took 1.4 s and the process exited 2 s after starting.

Set `TRACING_CAPTURE_CONTENT=false` to send sizes only, without prompts, answers or review text.
The trace data stays on the local Langfuse.

## Latency

A profile of three questions (2026-12-11) showed:
- The slow first question came from loading the models: the first search took 9.3 s, while a
  warm search takes 160 ms.
- Warm Gemini calls take about 1.1 s each.
- The remaining spikes came from transport retries.

Two changes followed:

- **Warm-up** (`AGENT_WARMUP=true`):
  - At startup, the API loads the embedder and the reranker in the background with zero LLM
    calls.
  - `GET /health` reports `warmup` (`pending`, `done`, `failed` or `disabled`) and `warmup_ms`.
  - `ask.py` and `eval_agent.py` take `--warmup/--no-warmup`, and report warm-up time apart
    from question latency.
- **Retry reasons:**
  - Each retry records its reason (`http_429`, `http_503`, `timeout`, `connection` and so on)
    and how long it waited.
  - Retries are logged at INFO, shown in eval summaries, and attached to Langfuse generations.
  - Server errors (5xx) back off from 0.5 s and rate limits (429) from 2 s, unless the server
    suggests a delay.
  - Read timeouts are not retried (`LLM_RETRY_429_BASE_SECONDS`, `LLM_RETRY_5XX_BASE_SECONDS`,
    `LLM_RETRY_TIMEOUTS`).

## Project layout

```
src/warehouse_agent/   application code
  retrieval/           vector, BM25, hybrid search and reranker
  sql/                 SQL guard, sandboxed executor, text-to-SQL tool
  agent/               LangGraph agent, evidence, citation and number checks, tracer hook
  api.py               FastAPI service (POST /ask, GET /health)
  llm.py               Gemini / Anthropic / fake LLM wrapper
scripts/               CLI entry points: ingest, ask, eval_*, check_services, chat (Streamlit UI)
db/init/               SQL run when the vector DB is first created
docs/knowledge/        data dictionary and metric definitions (RAG corpus)
docs/plans/            implementation plans per phase
docs/PROGRESS.md       project status tracker and session log
eval/                  golden sets (retrieval, sql_golden.jsonl, agent_golden.jsonl)
tests/                 pytest suite (no network, no real LLM, no model loading)
```

## Contributing (humans and AI agents)

Read [AGENTS.md](AGENTS.md) first, then [docs/PROGRESS.md](docs/PROGRESS.md). The tracker
is the source of truth for what is done and what comes next. Run `uv run pytest -q`
before and after changes; the suite makes zero live model calls.

## Roadmap

- [x] Phase 0: repo skeleton, docker-compose, config
- [x] Phase 1: ingestion (CSVs to DuckDB; reviews and docs to pgvector)
- [x] Phase 2: retrieval (vector, BM25, hybrid + reranker)
- [x] Phase 3: text-to-SQL tool with guardrails
- [x] Phase 4: LangGraph agent
- [x] Phase 5: FastAPI + Streamlit UI
- [x] Phase 6: Langfuse tracing + RAGAS-style evaluation, warm-up and retry logging
- [ ] Phase 7: architecture, design decisions, results
