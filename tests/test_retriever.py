"""Retriever orchestration: fakes for the unit cases, local Postgres for one integration case.

The integration case is skipped if Postgres is down. It uses a separate table,
documents_test_ret, and drops it afterwards. No real model is ever loaded.
"""

import json

import numpy as np
import psycopg
import pytest

from warehouse_agent.config import get_settings
from warehouse_agent.documents import Document
from warehouse_agent.retrieval.bm25 import BM25Searcher, fetch_rows
from warehouse_agent.retrieval.retriever import Retriever
from warehouse_agent.retrieval.types import Filters, Hit
from warehouse_agent.retrieval.vector import VectorSearcher
from warehouse_agent.vectorstore import connect, ensure_schema, sync_source


def _hit(id, source="review", **kw):
    return Hit(id, source, f"s{id}", 0, f"text {id}", {"file": "f", "section": "s"}, **kw)


class FakeVector:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search(self, query, filters, limit):
        self.calls.append((query, filters, limit))
        return [_copy(h, vector_rank=i) for i, h in enumerate(self.hits, start=1)]


def _copy(h, **kw):
    return Hit(
        h.id, h.source, h.source_id, h.chunk_index, h.content, h.metadata, h.score,
        **{"vector_rank": h.vector_rank, "bm25_rank": h.bm25_rank, **kw},
    )


class FakeBM25:
    def __init__(self, by_source):
        self.by_source = by_source
        self.calls = []

    def search(self, query, filters, limit):
        self.calls.append((query, filters, limit))
        return {
            s: [_copy(h, bm25_rank=i) for i, h in enumerate(self.by_source[s], start=1)]
            for s in filters.sources
        }


class FakeReranker:
    def __init__(self):
        self.sizes = []

    def score(self, query, passages):
        self.sizes.append(len(passages))
        return [float(len(p)) for p in passages]


def test_vector_only():
    vec = FakeVector([_hit(1), _hit(2), _hit(3)])
    bm = FakeBM25({"review": [], "knowledge": []})
    hits = Retriever(vec, bm).search("q", k=2, mode="vector", rerank=False)
    assert [h.id for h in hits] == [1, 2]
    assert all(h.score == h.rrf_score for h in hits)
    assert bm.calls == []


def test_bm25_interleaves_sources():
    bm = FakeBM25(
        {
            "review": [_hit(1), _hit(2)],
            "knowledge": [_hit(11, "knowledge"), _hit(12, "knowledge")],
        }
    )
    hits = Retriever(None, bm).search("q", k=4, mode="bm25", rerank=False)
    assert [h.id for h in hits] == [1, 11, 2, 12]
    assert [h.bm25_rank for h in hits] == [1, 1, 2, 2]


def test_hybrid_shared_doc_first_with_both_ranks():
    vec = FakeVector([_hit(1), _hit(2)])
    bm = FakeBM25({"review": [_hit(3), _hit(2)], "knowledge": []})
    hits = Retriever(vec, bm).search("q", mode="hybrid", rerank=False)
    assert hits[0].id == 2
    assert hits[0].vector_rank == 2 and hits[0].bm25_rank == 2
    assert {h.id for h in hits} == {1, 2, 3}


def test_rerank_reorders_and_truncates():
    vec = FakeVector([_hit(i) for i in range(1, 6)])
    for i, h in enumerate(vec.hits):
        h.content = "x" * (i + 1)  # longer text, higher fake score: reverse of vector order
    rr = FakeReranker()
    r = Retriever(vec, None, rr, rerank_top_n=4)
    hits = r.search("q", k=2, mode="vector", rerank=True)
    assert rr.sizes == [4]
    assert [h.id for h in hits] == [4, 3]
    assert all(h.score == h.rerank_score for h in hits)
    assert all(h.rrf_score is not None for h in hits)


def test_rerank_pool_never_smaller_than_k():
    vec = FakeVector([_hit(i) for i in range(1, 6)])
    rr = FakeReranker()
    hits = Retriever(vec, None, rr, rerank_top_n=2).search("q", k=4, mode="vector", rerank=True)
    assert rr.sizes == [4]
    assert len(hits) == 4


def test_k_larger_than_candidates_sets_limit():
    vec = FakeVector([_hit(1)])
    bm = FakeBM25({"review": [], "knowledge": []})
    Retriever(vec, bm, candidates=5).search("q", k=20, mode="hybrid", rerank=False)
    assert vec.calls[0][2] == 20
    assert bm.calls[0][2] == 20
    Retriever(vec, bm, candidates=50).search("q", k=3, mode="hybrid", rerank=False)
    assert vec.calls[1][2] == 50


def test_defaults_used():
    vec = FakeVector([_hit(1)])
    bm = FakeBM25({"review": [], "knowledge": []})
    r = Retriever(vec, bm, default_mode="vector", default_rerank=False)
    assert [h.id for h in r.search("q")] == [1]
    assert bm.calls == []


def test_filters_passed_through():
    vec = FakeVector([])
    bm = FakeBM25({"review": [], "knowledge": []})
    f = Filters(max_score=2)
    Retriever(vec, bm).search("q", mode="hybrid", filters=f, rerank=False)
    assert vec.calls[0][1] is f
    assert bm.calls[0][1] is f


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"query": "  "}, ValueError),
        ({"query": "q", "k": 0}, ValueError),
        ({"query": "q", "k": 101}, ValueError),
        ({"query": "q", "mode": "foo"}, ValueError),
        ({"query": "q", "mode": "vector", "rerank": True}, ValueError),
        ({"query": "q", "mode": "bm25", "rerank": False}, RuntimeError),
    ],
)
def test_errors(kwargs, error):
    r = Retriever(FakeVector([_hit(1)]), None)
    with pytest.raises(error):
        r.search(**kwargs)


def test_vector_missing_raises():
    with pytest.raises(RuntimeError):
        Retriever(None, FakeBM25({})).search("q", mode="vector", rerank=False)


def test_close_without_conn_is_noop():
    Retriever(None, None).close()


def test_from_settings_is_lazy():
    try:
        connect(get_settings().pg_dsn).close()
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable")
    r = Retriever.from_settings()
    try:
        assert r.default_mode == get_settings().retrieval_mode
        assert r.reranker.__dict__.get("model") is None  # cached_property not loaded
    finally:
        r.close()
    assert r._conn is None


TABLE = "documents_test_ret"
DIM = 4
VECTORS = {
    "pessimo produto quebrado": [1, 0, 0, 0],
    "entrega rapida": [0, 1, 0, 0],
    "produto chegou quebrado": [0.9, 0.1, 0, 0],
    "refunds policy": [0, 0, 1, 0],
}


def _embed(texts):
    return np.array([VECTORS[t] for t in texts], dtype=np.float32)


@pytest.fixture
def conn():
    try:
        c = connect(get_settings().pg_dsn, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable")
    c.execute(f"DROP TABLE IF EXISTS {TABLE}")
    ensure_schema(c, DIM, table=TABLE)

    def meta(score, day):
        return {
            "review_score": score,
            "customer_state": "SP",
            "categories": ["toys"],
            "review_date": day,
        }

    reviews = [
        Document("review", "r1", 0, "pessimo produto quebrado", meta(1, "2018-01-10")),
        Document("review", "r2", 0, "entrega rapida", meta(5, "2018-02-10")),
        Document("review", "r3", 0, "produto chegou quebrado", meta(2, "2018-03-10")),
    ]
    know = [
        Document("knowledge", "k.md", 0, "refunds policy", {"file": "k.md", "title": "K", "section": "S"})
    ]
    sync_source(c, "review", reviews, _embed, table=TABLE)
    sync_source(c, "knowledge", know, _embed, table=TABLE)
    yield c
    c.execute(f"DROP TABLE IF EXISTS {TABLE}")
    c.close()


def test_integration_hybrid_filtered(conn):
    retriever = Retriever(
        VectorSearcher(conn, lambda q: np.array([1, 0, 0, 0]), TABLE),
        BM25Searcher(lambda s: fetch_rows(conn, s, TABLE)),
        FakeReranker(),
    )
    hits = retriever.search("quebrado", k=5, mode="hybrid", filters=Filters(max_score=2))
    assert hits
    assert all(h.metadata["review_score"] <= 2 for h in hits)
    assert any("quebrado" in h.content for h in hits)
    assert all(h.rerank_score is not None for h in hits)
    json.dumps([h.to_dict() for h in hits])
