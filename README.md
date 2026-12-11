# Ask the Data Warehouse

A chat assistant that answers business questions about a Brazilian e-commerce marketplace
(the [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)). It
combines **text-to-SQL** over structured tables with **retrieval-augmented generation (RAG)**
over ~100k free-text customer reviews and a set of metric definitions, and it cites its sources.

> Status: work in progress. Phases 0, 1 and 2 (retrieval) are done.

## Stack

| Concern         | Choice                                                        |
|-----------------|---------------------------------------------------------------|
| Structured data | DuckDB                                                        |
| Vector store    | Postgres 17 + pgvector                                        |
| Embeddings      | multilingual-e5-base via sentence-transformers (local)        |
| Retrieval       | pgvector + BM25 (bm25s), RRF fusion, local cross-encoder reranker |
| LLM             | Gemini (free tier) by default; Claude optional (`LLM_PROVIDER`) |
| Agent           | LangGraph                                                     |
| API / UI        | FastAPI + Streamlit                                           |
| Observability   | Langfuse v3 (self-hosted)                                     |
| Evaluation      | RAGAS on a golden question set                                |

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

## Project layout

```
src/warehouse_agent/   application code (config, ingestion, retrieval, tools, agent)
scripts/               one-off commands (download data, check services)
db/init/               SQL run when the vector DB is first created
docs/knowledge/        data dictionary and metric definitions (RAG corpus)
eval/                  retrieval evaluation sets (knowledge questions, review proxy queries)
docs/plans/            implementation plans per phase
tests/                 pytest suite
```

## Roadmap

- [x] Phase 0: repo skeleton, docker-compose, config
- [x] Phase 1: ingestion (CSVs to DuckDB; reviews and docs to pgvector)
- [x] Phase 2: retrieval (vector, BM25, hybrid + reranker)
- [ ] Phase 3: text-to-SQL tool with guardrails
- [ ] Phase 4: LangGraph agent
- [ ] Phase 5: FastAPI + Streamlit UI
- [ ] Phase 6: Langfuse tracing + RAGAS evaluation
- [ ] Phase 7: architecture, design decisions, results
