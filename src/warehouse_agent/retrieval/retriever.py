"""Retriever: vector and/or BM25 candidates, fused with RRF, optionally reranked."""

import psycopg

from warehouse_agent.config import Settings, get_settings
from warehouse_agent.embeddings import Embedder
from warehouse_agent.retrieval.bm25 import BM25Searcher, fetch_rows
from warehouse_agent.retrieval.fusion import rrf
from warehouse_agent.retrieval.rerank import CrossEncoderReranker, Reranker
from warehouse_agent.retrieval.types import Filters, Hit, Mode
from warehouse_agent.retrieval.vector import VectorSearcher
from warehouse_agent.vectorstore import DEFAULT_TABLE, connect

MODES = ("vector", "bm25", "hybrid")
MAX_K = 100


class Retriever:
    def __init__(
        self,
        vector: VectorSearcher | None,
        bm25: BM25Searcher | None,
        reranker: Reranker | None = None,
        *,
        rrf_k: int = 60,
        candidates: int = 50,
        rerank_top_n: int = 50,
        default_mode: Mode = "hybrid",
        default_rerank: bool = True,
        conn: psycopg.Connection | None = None,
    ):
        self.vector = vector
        self.bm25 = bm25
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.rerank_top_n = rerank_top_n
        self.default_mode = default_mode
        self.default_rerank = default_rerank
        self._conn = conn  # set only when this instance owns the connection

    @classmethod
    def from_settings(
        cls, settings: Settings | None = None, table: str = DEFAULT_TABLE
    ) -> "Retriever":
        """Wire everything from settings. No model loads until the first search."""
        s = settings or get_settings()
        conn = connect(s.pg_dsn, autocommit=True)
        embedder = Embedder(s.embedding_model, s.embedding_batch_size)
        return cls(
            VectorSearcher(conn, embedder.embed_query, table, s.vector_ef_search),
            BM25Searcher(lambda source: fetch_rows(conn, source, table)),
            CrossEncoderReranker(s.reranker_model, s.reranker_max_length, s.reranker_batch_size),
            rrf_k=s.rrf_k,
            candidates=s.retrieval_candidates,
            rerank_top_n=s.rerank_top_n,
            default_mode=s.retrieval_mode,
            default_rerank=s.rerank_enabled,
            conn=conn,
        )

    def search(
        self,
        query: str,
        k: int = 10,
        mode: Mode | None = None,
        filters: Filters | None = None,
        rerank: bool | None = None,
    ) -> list[Hit]:
        if not query or not query.strip():
            raise ValueError("query must not be empty")
        if not 1 <= k <= MAX_K:
            raise ValueError(f"k must be between 1 and {MAX_K}, got {k}")
        mode = mode or self.default_mode
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        rerank = self.default_rerank if rerank is None else rerank
        filters = filters or Filters()
        if rerank and self.reranker is None:
            raise ValueError("rerank requested but this Retriever has no reranker")
        if mode in ("vector", "hybrid") and self.vector is None:
            raise RuntimeError(f"mode {mode!r} needs a vector searcher")
        if mode in ("bm25", "hybrid") and self.bm25 is None:
            raise RuntimeError(f"mode {mode!r} needs a BM25 searcher")

        n = max(self.candidates, k)
        lists: list[list[Hit]] = []
        if mode in ("vector", "hybrid"):
            lists.append(self.vector.search(query, filters, n))
        if mode in ("bm25", "hybrid"):
            # Per-source BM25 scores are not comparable, so each source is its own list.
            lists.extend(self.bm25.search(query, filters, n).values())
        fused = rrf(lists, self.rrf_k)

        if not rerank:
            return fused[:k]
        top = fused[: max(self.rerank_top_n, k)]
        scores = self.reranker.score(query, [h.content for h in top])
        for hit, score in zip(top, scores, strict=True):
            hit.rerank_score = hit.score = score
        top.sort(key=lambda h: h.score, reverse=True)  # stable
        return top[:k]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
