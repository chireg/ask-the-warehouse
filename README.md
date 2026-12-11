# Ask the Data Warehouse

[![tests](https://github.com/chireg/ask-the-warehouse/actions/workflows/tests.yml/badge.svg)](https://github.com/chireg/ask-the-warehouse/actions/workflows/tests.yml)

A chat assistant that answers business questions about a Brazilian e-commerce marketplace
(the [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)). It
combines **text-to-SQL** over structured tables with **retrieval-augmented generation (RAG)**
over about 42k customer reviews with text and a set of metric definitions, and it cites its sources.

> Status: Phases 0 to 7 are done. Local only, bound to `127.0.0.1`.

## Example

> **Q:** What was total GMV, and how is GMV defined?
>
> **A:** R$13,494,400.74 [S1]
>
> GMV sums item prices. It excludes freight and orders marked canceled or unavailable. [K1]

```sql
SELECT SUM(i.price) AS total_gmv
FROM order_items i
JOIN orders o USING (order_id)
WHERE o.order_status NOT IN ('canceled', 'unavailable');
```

`[S1]` is the SQL result, `[K1]` a metric-definition chunk. Reviews are cited as `[R1]`.

The data and the agent work in Brazilian reals. The chat shows money in US dollars at a fixed
rate (`USD_PER_BRL`, default 0.18), so the example above appears as US$2,428,992.13. It also shows
cited reviews in English, translated by flash-lite, with the Portuguese original below.

![Browser chat showing the GMV example](docs/assets/chat.webp)

## Results at a glance

Single runs on 2026-12-11 with `gemini-3.5-flash-lite`, on golden sets the author wrote. One or
two cases is noise. Method, per-case tables and limits: [docs/results.md](docs/results.md). The
Phase 6 logs are committed in [eval/results/phase6/](eval/results/phase6/).

| Eval | Result |
|---|---|
| Retrieval (vector + rerank, 0 LLM calls) | knowledge MRR@10 0.927, review score agreement 95.0% |
| Text-to-SQL, 20 questions | 19/20 execution accuracy |
| Agent route, 20 questions | 20/20 accepted and preferred routes |
| Agent answers, 20 questions | 19/20 in Phase 4; 18/20 in the Phase 6 re-run, 20/20 after two fixes (not one clean run) |
| Answer quality (Gemma judge, n=16) | faithfulness 1.000, relevancy 0.879, utilization 0.994, recall 1.000 (n=13) |
| Latency, Phase 6 | median 5.0 s, p95 12.2 s |

## How it works

```mermaid
flowchart LR
    chat["Streamlit chat"] -->|"POST /ask"| api["FastAPI"]
    cli["CLI: scripts/ask.py"] --> agent["Agent (LangGraph)"]
    api --> agent
    agent --> sqltool["SQL tool"] --> duck[("DuckDB")]
    agent --> retr["Retriever"] --> vdb[("Postgres + pgvector")]
    agent -->|"1-4 calls per question"| gem["Gemini API"]
    agent -.->|"optional"| lf["Langfuse"]
```

- A planner picks a route: SQL, retrieval, both, or none (off-topic or unanswerable).
- The SQL route writes one query; a static guard checks it and it runs in a read-only sandbox.
- The retrieval route searches reviews and knowledge docs with vector search and a local reranker.
- The answer is written from bounded evidence; a deterministic check removes unknown citations
  and flags unsupported numbers. The caller supplies the conversation history.

Graph, request flow, guardrails, failure modes and configuration: [docs/architecture.md](docs/architecture.md).

## Design decisions

The reasons behind the main choices are in [docs/decisions/](docs/decisions/README.md).

- [Own thin LLM wrapper](docs/decisions/0004-own-llm-wrapper.md), not LangChain chat models.
- [Fixed plan-then-execute graph](docs/decisions/0006-fixed-dag-not-react.md), not a ReAct loop.
- [A cap of 4 LLM calls per question](docs/decisions/0007-llm-call-budget.md).
- [SQL guard plus a sandboxed read-only DuckDB](docs/decisions/0008-sql-guard-and-sandbox.md).
- [An in-house RAGAS-style judge](docs/decisions/0014-in-house-ragas-lite.md) instead of the `ragas` library.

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

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and a Docker runtime (OrbStack, Docker Desktop or Colima).

```bash
cp .env.example .env
# LLM: set GEMINI_API_KEY (free, from https://aistudio.google.com/apikey), or set
# LLM_PROVIDER=anthropic and use Anthropic Workload Identity Federation or an API key.
# Generate the three Langfuse secrets with: openssl rand -hex 32
uv sync                                  # installs the dependencies (needs Python 3.11+; developed on 3.12)
uv run python scripts/download_data.py   # ~43 MB download, no Kaggle account needed
docker compose up -d                     # Postgres+pgvector, Langfuse
uv run python scripts/check_services.py  # verifies everything is wired up
uv run python scripts/ingest.py          # CSVs to DuckDB, reviews and docs to pgvector
uv run pytest
```

Langfuse UI: http://localhost:3000 (log in with `LANGFUSE_ADMIN_EMAIL` / `LANGFUSE_ADMIN_PASSWORD`).
The first ingest downloads the embedding model (about 1.1 GB). Ingestion details:
[docs/architecture.md](docs/architecture.md).

## Usage

### Command line
```bash
uv run python scripts/ask.py "What is the late delivery rate?"   # 1 to 4 live LLM calls
```

### API and chat
Run each in its own terminal, from the repo root.
```bash
uv run uvicorn warehouse_agent.api:app --host 127.0.0.1 --port 8000 --workers 1
uv run streamlit run scripts/chat.py --server.address 127.0.0.1 --server.port 8501
```

Open [the chat](http://127.0.0.1:8501). `POST /ask` takes `{"question":"What is GMV?","history":[]}`
([API docs](http://127.0.0.1:8000/docs)). Opening the UI or `GET /health` uses 0 LLM calls.
`POST /translate` turns cited reviews into English: 1 flash-lite call per answer with new reviews.
The API starts it in the background as soon as `/ask` answers, and caches the results in
`.cache/translate`. Set `TRANSLATE_REVIEWS=false` to turn it off.
Set `API_BASE_URL` and `API_TIMEOUT_SECONDS` in `.env` to change the UI's connection.

### Tracing
Set `TRACING=langfuse` in `.env` (the code default is `none`) or pass `--tracing langfuse` to
`ask.py`, which prints a link to the trace. If Langfuse is down, tracing turns itself off. Set
`TRACING_CAPTURE_CONTENT=false` to send sizes only. Trace contents: [docs/architecture.md](docs/architecture.md).

## Cost and limits
- The default model is `gemini-3.5-flash-lite` on the free tier. Daily quotas are small: check
  them before a live run. A question uses 1 to 4 LLM calls (`AGENT_MAX_LLM_CALLS=4`), plus retries.
- The Anthropic path exists but is never called live. `ask.py`, `eval_agent.py` and `eval_sql.py`
  refuse `LLM_PROVIDER=anthropic` unless you pass `--allow-paid`.
- Prompts, SQL results and review text are sent to Google when you use Gemini. Embeddings, reranking
  and the SQL sandbox run locally.

## Evaluation
```bash
uv run python scripts/eval_sql.py --dry-run                  # 0 LLM calls
uv run python scripts/eval_agent.py --dry-run                # 0 LLM calls
uv run python scripts/eval_retrieval.py                      # 0 LLM calls, local models
```

Live runs, call counts and the judge commands: [docs/results.md](docs/results.md#11-reproduce).
Logs in `eval/runs/` are git-ignored.

## Docs

- [docs/architecture.md](docs/architecture.md): components, request flow, guardrails, configuration.
- [docs/decisions/](docs/decisions/README.md): 17 architecture decision records.
- [docs/results.md](docs/results.md): every eval number, with method and limits.
- [docs/knowledge/](docs/knowledge/) (RAG corpus), [docs/plans/](docs/plans/) (plan per phase),
  [docs/PROGRESS.md](docs/PROGRESS.md) (tracker), [AGENTS.md](AGENTS.md) (rules for AI agents).

## Project layout

```
src/warehouse_agent/   application code
  retrieval/           vector, BM25, hybrid search and reranker
  sql/                 SQL guard, sandboxed executor, text-to-SQL tool
  agent/               LangGraph agent, evidence, citation and number checks, tracer hook
  judge/               RAGAS-style metrics, Gemma runner and cache (eval only)
  api.py               FastAPI service (POST /ask, POST /translate, GET /health)
  translate.py         review translation for the chat, with a disk cache
  llm.py               Gemini / Anthropic / fake LLM wrapper
scripts/               CLI entry points: ingest, ask, eval_*, check_services, chat (Streamlit UI)
db/init/               SQL run when the vector DB is first created
docs/                  knowledge/ (RAG corpus), decisions/ (ADRs), plans/, PROGRESS.md
eval/                  golden sets (retrieval, sql_golden.jsonl, agent_golden.jsonl)
tests/                 pytest suite (no network, no real LLM, no model loading)
```

## Contributing (humans and AI agents)

Read [AGENTS.md](AGENTS.md) first, then [docs/PROGRESS.md](docs/PROGRESS.md). The tracker
is the source of truth for what is done and what comes next. Run `uv run pytest -q`
before and after changes; the suite makes zero live model calls.

## Data and license

The Olist data is not redistributed here; `download_data.py` fetches it under its own Kaggle
license (CC BY-NC-SA 4.0). The repository has no license file: all rights to the code are reserved.

## Roadmap

- [x] Phase 0: repo skeleton, docker-compose, config
- [x] Phase 1: ingestion (CSVs to DuckDB; reviews and docs to pgvector)
- [x] Phase 2: retrieval (vector, BM25, hybrid + reranker)
- [x] Phase 3: text-to-SQL tool with guardrails
- [x] Phase 4: LangGraph agent
- [x] Phase 5: FastAPI + Streamlit UI
- [x] Phase 6: Langfuse tracing + RAGAS-style evaluation, warm-up and retry logging
- [x] Phase 7: architecture, design decisions, results

Possible next steps: fuse the plan and SQL calls, compare with the `ragas` library on 2 samples,
Langfuse datasets, Langfuse server v4 with SDK v5.
