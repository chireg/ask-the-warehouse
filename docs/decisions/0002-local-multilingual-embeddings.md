# 0002. Local `multilingual-e5-base` embeddings; reviews stay in Portuguese

- Status: Accepted (2026-12-11)
- Phase: 1  ·  Sources: `docs/PROGRESS.md` §4 and §6; `README.md` (Ingestion, Retrieval); `docs/plans/phase2-retrieval.md` §0 and §3; `src/warehouse_agent/config.py` (`embedding_model`, `embedding_dim`); `src/warehouse_agent/embeddings.py`

## Context

42,429 reviews have text, and they are in Portuguese (`docs/PROGRESS.md` §4). Users ask in English
and sometimes in Portuguese. The app is cost-sensitive and the user wants free, local options
first (`AGENTS.md`, `docs/PROGRESS.md` §6). Embedding 42k reviews through a paid API, or
translating them first with an LLM, would spend money on bulk work. Memory is also limited:
Phase 2 notes 16 GB shared with Docker, e5 at about 1.1 GB and the reranker at about 0.5 GB.

## Options considered

| Option | For | Against |
|---|---|---|
| Local `intfloat/multilingual-e5-base`, 768 dims, reviews kept in Portuguese | Free per call. Runs on Apple MPS. Multilingual, so English questions match Portuguese text. Needs `query: ` and `passage: ` prefixes, which `embeddings.py` adds | About 1.1 GB model download and RAM. First load is slow (9.3 s cold start, see [0016](0016-warmup-and-retry-logging.md)) |
| Translate the reviews to English with Claude, then embed | English-only pipeline | Rejected for cost (`docs/PROGRESS.md` §6): bulk LLM calls on 42k reviews |
| Translate English queries to Portuguese before BM25 | Could help BM25 across languages | Needs an LLM call per query. Phase 2 §3 left it out of scope under the no-paid-API constraint; the free Gemini tier was noted as possible later |

## Decision

Embed reviews and knowledge chunks locally with `intfloat/multilingual-e5-base` (768 dims) and keep
the reviews in Portuguese. Quote them in Portuguese with an English translation in answers, as
`docs/knowledge/data_caveats.md` asks.

## Consequences

- Positive: embedding cost is zero per call. No review text leaves the machine during ingestion.
  English questions match Portuguese reviews through the vector search (review score agreement
  95.0% with vector, see [0003](0003-vector-plus-rerank-default.md)).
- Negative / accepted costs:
  - BM25 barely matches English questions to Portuguese reviews, because it only hits on shared
    words such as cognates (`README.md` Retrieval). The keyword mode is weak across languages.
  - The embedding model is tied to the stored vectors. Changing `EMBEDDING_MODEL` or
    `EMBEDDING_DIM` means re-embedding all documents.
  - Whether Portuguese or English planner queries retrieve better is untested
    (`docs/plans/phase4-agent.md` §3).
  - No source records a comparison with another embedding model. The choice is recorded as made,
    not as benchmarked against alternatives.
- Measured outcome: retrieval numbers in [../results.md](../results.md). Vector gives knowledge MRR
  0.923 and review score agreement 95.0% (`README.md` retrieval table).

## Revisit when

Review quality for English queries becomes the bottleneck, or the model's memory cost blocks
running with Docker on a 16 GB machine.
