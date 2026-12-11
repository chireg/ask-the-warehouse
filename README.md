# Ask the Data Warehouse

A chat assistant that answers business questions about a Brazilian e-commerce marketplace
(the [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)). It
combines **text-to-SQL** over structured tables with **retrieval-augmented generation (RAG)**
over ~100k free-text customer reviews and a set of metric definitions, and it cites its sources.

> Status: work in progress. Phases 0 (infrastructure) and 1 (ingestion) are done.

## Stack

| Concern         | Choice                                                        |
|-----------------|---------------------------------------------------------------|
| Structured data | DuckDB                                                        |
| Vector store    | Postgres 17 + pgvector                                        |
| Embeddings      | multilingual-e5-base via sentence-transformers (local)        |
| LLM             | Claude via the Anthropic API                                  |
| Agent           | LangGraph                                                     |
| API / UI        | FastAPI + Streamlit                                           |
| Observability   | Langfuse v3 (self-hosted)                                     |
| Evaluation      | RAGAS on a golden question set                                |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a Docker runtime (OrbStack, Docker Desktop or Colima).

```bash
cp .env.example .env
# Anthropic auth uses Workload Identity Federation: fill in ANTHROPIC_FEDERATION_RULE_ID,
# ANTHROPIC_ORGANIZATION_ID and ANTHROPIC_IDENTITY_TOKEN_FILE (an API key also works).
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

## Project layout

```
src/warehouse_agent/   application code (config, ingestion, retrieval, tools, agent)
scripts/               one-off commands (download data, check services)
db/init/               SQL run when the vector DB is first created
docs/knowledge/        data dictionary and metric definitions (RAG corpus)
eval/                  golden questions and evaluation results
tests/                 pytest suite
```

## Roadmap

- [x] Phase 0: repo skeleton, docker-compose, config
- [x] Phase 1: ingestion (CSVs to DuckDB; reviews and docs to pgvector)
- [ ] Phase 2: retrieval (vector, BM25, hybrid + reranker)
- [ ] Phase 3: text-to-SQL tool with guardrails
- [ ] Phase 4: LangGraph agent
- [ ] Phase 5: FastAPI + Streamlit UI
- [ ] Phase 6: Langfuse tracing + RAGAS evaluation
- [ ] Phase 7: architecture, design decisions, results
