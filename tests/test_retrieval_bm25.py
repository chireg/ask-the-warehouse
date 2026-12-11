"""BM25 tests: unit tests use in-memory Hits; the fetch_rows test needs the local Postgres."""

import numpy as np
import psycopg
import pytest
import Stemmer

from warehouse_agent.config import get_settings
from warehouse_agent.documents import Document
from warehouse_agent.retrieval.bm25 import (
    BM25Index,
    BM25Searcher,
    fetch_rows,
    strip_accents,
    tokenize,
)
from warehouse_agent.retrieval.types import Filters, Hit
from warehouse_agent.vectorstore import connect, ensure_schema, sync_source

TABLE = "documents_test_bm25"


def _review(i, text, score):
    return Hit(i, "review", f"r{i}", 0, text, {"review_score": score})


def _knowledge(i, text, section):
    return Hit(i, "knowledge", f"k{i}", 0, text, {"file": "f.md", "section": section})


REVIEWS = [
    _review(1, "Produto chegou quebrado", 1),
    _review(2, "Entrega rápida, recomendo", 5),
    _review(3, "Não recebi o produto", 1),
    _review(4, "Produto ótimo, entrega no prazo", 5),
    _review(5, "Veio quebrada a tampa", 2),
]
KNOWLEDGE = [
    _knowledge(10, "Freight ratio is freight value divided by price.", "freight"),
    _knowledge(11, "Delivery delay is days past the estimated date.", "delay"),
    _knowledge(12, "Review score ranges from one to five.", "score"),
]


@pytest.fixture
def reviews():
    return BM25Index(REVIEWS, "portuguese")


def test_strip_accents():
    assert strip_accents("não é rápido") == "nao e rapido"


def test_tokenize_portuguese():
    stem = Stemmer.Stemmer("portuguese").stemWord
    tokens = tokenize("Não recebi o produto!", "portuguese")
    assert stem("recebi") in tokens
    assert stem("produto") in tokens
    assert "nao" not in tokens  # a stopword once accents are stripped
    assert "o" not in tokens


def test_tokenize_english():
    stem = Stemmer.Stemmer("english").stemWord
    tokens = tokenize("Deliveries were late 2017", "english")
    assert stem("deliveries") in tokens
    assert stem("late") in tokens
    assert "were" not in tokens
    assert "2017" not in tokens


def test_stemming_matches_inflected_forms(reviews):
    # "quebrado" and "quebrada" share a stem; the shorter doc 5 may outrank doc 1.
    hits = reviews.search("quebrado", Filters(), 10)
    assert {h.id for h in hits} == {1, 5}


def test_accent_folding(reviews):
    hits = reviews.search("entrega rapida", Filters(), 10)
    assert hits[0].id == 2


def test_filter_masks_documents(reviews):
    hits = reviews.search("quebrado", Filters(min_score=2), 10)
    assert [h.id for h in hits] == [5]


def test_unknown_term_and_empty_filter_return_nothing(reviews):
    assert reviews.search("xyzzy", Filters(), 10) == []
    assert reviews.search("produto", Filters(min_score=3, max_score=3), 10) == []


def test_limit_above_corpus_size(reviews):
    assert reviews.search("produto", Filters(), 1000)


def test_ranks_and_scores(reviews):
    hits = reviews.search("produto", Filters(), 10)
    assert [h.bm25_rank for h in hits] == list(range(1, len(hits) + 1))
    assert all(h.bm25_score > 0 for h in hits)
    assert hits == sorted(hits, key=lambda h: -h.bm25_score)


def test_search_does_not_mutate_corpus(reviews):
    reviews.search("produto", Filters(), 10)
    assert all(d.bm25_rank is None for d in REVIEWS)


def test_empty_corpus():
    assert BM25Index([], "portuguese").search("produto", Filters(), 5) == []


def test_knowledge_corpus():
    hits = BM25Index(KNOWLEDGE, "english").search("freight ratio", Filters(), 3)
    assert hits[0].id == 10


class Loader:
    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, source):
        self.calls.append(source)
        return {"review": REVIEWS, "knowledge": KNOWLEDGE}[source]


def test_searcher_builds_lazily_and_caches():
    load = Loader()
    searcher = BM25Searcher(load)
    assert load.calls == []
    searcher.search("produto", Filters(source="review"), 5)
    searcher.search("produto", Filters(source="review"), 5)
    assert load.calls == ["review"]
    assert "review" in searcher.build_seconds
    searcher.refresh()
    searcher.search("produto", Filters(source="review"), 5)
    assert load.calls == ["review", "review"]


def test_searcher_sources():
    load = Loader()
    searcher = BM25Searcher(load)
    both = searcher.search("freight produto", Filters(), 5)
    assert set(both) == {"review", "knowledge"}
    load.calls.clear()
    searcher.refresh()
    only = searcher.search("freight", Filters(source="knowledge"), 5)
    assert set(only) == {"knowledge"}
    assert load.calls == ["knowledge"]


@pytest.fixture
def conn():
    try:
        c = connect(get_settings().pg_dsn)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable")
    c.execute(f"DROP TABLE IF EXISTS {TABLE}")
    c.commit()
    ensure_schema(c, 4, table=TABLE)
    yield c
    c.rollback()
    c.execute(f"DROP TABLE IF EXISTS {TABLE}")
    c.commit()
    c.close()


def test_fetch_rows(conn):
    docs = [
        Document("review", "b", 0, "segundo", {"review_score": 4}),
        Document("review", "a", 1, "primeiro", {"review_score": 1}),
        Document("knowledge", "k", 0, "other source", {"file": "f.md", "section": "s"}),
    ]
    embed = lambda texts: np.ones((len(texts), 4), dtype=np.float32)  # noqa: E731
    sync_source(conn, "review", docs[:2], embed, table=TABLE)
    sync_source(conn, "knowledge", docs[2:], embed, table=TABLE)
    rows = fetch_rows(conn, "review", TABLE)
    assert [(r.source, r.source_id, r.chunk_index, r.content) for r in rows] == [
        ("review", "b", 0, "segundo"),
        ("review", "a", 1, "primeiro"),
    ]
    assert rows[0].metadata == {"review_score": 4}
    assert rows[0].id < rows[1].id
    assert rows[0].bm25_rank is None
