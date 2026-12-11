# 0003. Retrieval default is vector + local cross-encoder rerank; BM25 and hybrid stay available

- Status: Accepted (2026-12-11)
- Phase: 2  ·  Sources: `README.md` (Retrieval and its evaluation table); `docs/plans/phase2-retrieval.md` §3 risks 1 and 2; `src/warehouse_agent/config.py` (`retrieval_mode`, `rerank_enabled`, `reranker_model`, `rerank_top_n`); `docs/plans/phase3-text-to-sql.md` §0

## Context

`Retriever` supports `vector`, `bm25` and `hybrid` (RRF, k=60), with optional reranking of the top
50 fused candidates. The reviews are Portuguese and the questions mostly English
([0002](0002-local-multilingual-embeddings.md)). Phase 2 flagged two risks before measuring: BM25 adds noise to
hybrid on reviews (risk 2), and a cross-encoder trained on same-language pairs may not help on
English-to-Portuguese pairs (risk 1). The default was chosen from the Phase 2 eval: 25 knowledge
questions and 8 review proxy queries, run on Apple M5 with MPS.

## Options considered

| Option | For | Against |
|---|---|---|
| `vector` | Median 15 ms. Review score agreement 95.0%, review keyword 78.8%, knowledge MRR 0.923 | No rerank; review keyword is lower than with rerank |
| `bm25` | Median 0 ms. Works on English knowledge docs and Portuguese keywords | Review score agreement 58.8%, review keyword 21.7% |
| `hybrid` | Best knowledge MRR, 0.940 | Review score agreement 76.2%, review keyword 56.2%: weak lexical matches dilute the review list |
| `vector` + rerank | Review keyword 86.2%, score agreement 95.0%, knowledge MRR 0.927 | Median 207 ms (p95 234 ms). Loads a 470 MB cross-encoder |
| `hybrid` + rerank | Score agreement 93.8%, review keyword 82.5% | Median 204 ms. Not better than vector + rerank on any review metric |

All numbers are from the `README.md` retrieval table (hit@1 0.88 and hit@5 1.00 for the vector and
hybrid modes, MRR@10 as listed).

## Decision

Default to `RETRIEVAL_MODE=vector` with `RERANK_ENABLED=true`. The reranker is
`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. Keep `bm25` and `hybrid` selectable per call.

## Consequences

- Positive: best or tied on every review metric. The median of 207 ms stays under 500 ms. The
  knowledge MRR gap between vector and hybrid (0.923 against 0.940) is under one question out of
  25, so it is within noise.
- Negative / accepted costs:
  - Reranking adds about 190 ms and a 470 MB model to memory.
  - The knowledge corpus is 33 chunks, the labels were written by the doc author, and the review
    metrics are proxies, not relevance judgements. Small gaps are noise.
  - Hybrid is not the default even though it has the best knowledge MRR. A per-source default
    (hybrid for knowledge, vector + rerank for reviews) was flagged in Phase 2 §3 and not built.
  - A stronger reranker, `BAAI/bge-reranker-v2-m3`, is about 2.3 GB and slower
    (`README.md`), so it was not adopted.
- Measured outcome: see the retrieval section of [../results.md](../results.md).
- Note: the SQL tool asks the retriever with `rerank=False`, because on knowledge docs vector
  without rerank gave MRR 0.923 against 0.927 (`docs/plans/phase3-text-to-sql.md` §0). That keeps
  the reranker out of the SQL path.

## Revisit when

The golden set grows beyond 33 knowledge chunks and 8 review proxies, or reviews get judged by
relevance labels instead of proxies. Revisit also if the latency of rerank becomes the main
share of an answer.
