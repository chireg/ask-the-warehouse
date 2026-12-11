"""VectorSearcher against the local Postgres (docker compose up -d). Skipped if it is down.

Uses a separate table, documents_test_vec, and drops it afterwards.
"""

import inspect

import numpy as np
import psycopg
import pytest

from warehouse_agent.config import get_settings
from warehouse_agent.documents import Document
from warehouse_agent.retrieval.types import Filters
from warehouse_agent.retrieval.vector import VectorSearcher
from warehouse_agent.vectorstore import connect, ensure_schema, sync_source

TABLE = "documents_test_vec"
DIM = 4
_B = np.array([0.9, 0.1, 0, 0], dtype=np.float32)
VECTORS = {
    "a": [1, 0, 0, 0],
    "b": _B / np.linalg.norm(_B),
    "c": [0, 1, 0, 0],
    "m": [1, 0, 0, 0],
}


def _embed(texts):
    return np.array([VECTORS[t] for t in texts], dtype=np.float32)


def _review(sid, score, state, cat, day):
    meta = {
        "review_score": score,
        "customer_state": state,
        "categories": [cat],
        "review_date": day,
    }
    return Document("review", sid, 0, sid, meta)


@pytest.fixture
def conn():
    try:
        c = connect(get_settings().pg_dsn, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable")
    c.execute(f"DROP TABLE IF EXISTS {TABLE}")
    ensure_schema(c, DIM, table=TABLE)
    reviews = [
        _review("a", 1, "SP", "toys", "2018-01-10"),
        _review("b", 5, "RJ", "toys", "2017-05-01"),
        _review("c", 2, "SP", "bed_bath_table", "2018-03-01"),
    ]
    know = [Document("knowledge", "m.md", 0, "m", {"file": "m.md", "title": "M", "section": "S"})]
    sync_source(c, "review", reviews, _embed, table=TABLE)
    sync_source(c, "knowledge", know, _embed, table=TABLE)
    yield c
    c.execute(f"DROP TABLE IF EXISTS {TABLE}")
    c.close()


@pytest.fixture
def searcher(conn):
    return VectorSearcher(conn, lambda q: np.array([1, 0, 0, 0]), table=TABLE)


def _ids(hits):
    return {h.source_id for h in hits}


def test_no_filters_sorted_and_ranked(searcher):
    hits = searcher.search("q", Filters(), 10)
    assert len(hits) == 4
    scores = [h.vector_score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert [h.vector_rank for h in hits] == [1, 2, 3, 4]
    assert scores[0] == pytest.approx(1.0)
    assert hits[0].score == hits[0].vector_score


def test_source_filter(searcher):
    assert _ids(searcher.search("q", Filters(source="knowledge"), 10)) == {"m.md"}


def test_max_score_filter(searcher):
    assert _ids(searcher.search("q", Filters(max_score=2), 10)) == {"a", "c"}


def test_category_and_state_filter(searcher):
    hits = searcher.search("q", Filters(category="toys", customer_state="SP"), 10)
    assert _ids(hits) == {"a"}


def test_date_from_filter(searcher):
    assert _ids(searcher.search("q", Filters(date_from="2018-01-01"), 10)) == {"a", "c"}


def test_limit(searcher):
    assert len(searcher.search("q", Filters(), 1)) == 1


def test_invalid_table_name(conn):
    with pytest.raises(ValueError):
        VectorSearcher(conn, lambda q: np.zeros(DIM), table="documents; DROP TABLE x")


def test_connection_left_idle(conn, searcher):
    searcher.search("q", Filters(), 10)
    assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE


def test_connect_accepts_autocommit():
    assert inspect.signature(connect).parameters["autocommit"].default is False
