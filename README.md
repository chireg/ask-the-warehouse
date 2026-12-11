# Ask the Data Warehouse

A chat assistant that answers business questions about a Brazilian e-commerce marketplace
(the [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)). It
combines **text-to-SQL** over structured tables with **retrieval-augmented generation (RAG)**
over ~100k free-text customer reviews and a set of metric definitions, and it cites its sources.

> Status: work in progress. Phase 0 (skeleton and infrastructure) is done.

## Stack

| Concern         | Choice                                                        |
|-----------------|---------------------------------------------------------------|
| Structured data | DuckDB                                                        |
| Vector store    | Postgres 17 + pgvector                                        |
| Embeddings      | sentence-transformers (local, swappable)                      |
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
uv run pytest
```

Langfuse UI: http://localhost:3000 (log in with `LANGFUSE_ADMIN_EMAIL` / `LANGFUSE_ADMIN_PASSWORD`).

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
- [ ] Phase 1: ingestion (CSVs to DuckDB; reviews and docs to pgvector)
- [ ] Phase 2: retrieval (vector, BM25, hybrid + reranker)
- [ ] Phase 3: text-to-SQL tool with guardrails
- [ ] Phase 4: LangGraph agent
- [ ] Phase 5: FastAPI + Streamlit UI
- [ ] Phase 6: Langfuse tracing + RAGAS evaluation
- [ ] Phase 7: architecture, design decisions, results
