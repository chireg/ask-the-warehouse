"""Integration tests against the local Postgres (docker compose up -d). Skipped if it is down.

They use a separate table, documents_test, and drop it afterwards.
"""

import numpy as np
import psycopg
import pytest

from warehouse_agent.config import get_settings
from warehouse_agent.documents import Document
from warehouse_agent.vectorstore import connect, ensure_schema, sync_source

TABLE = "documents_test"
DIM = 4


@pytest.fixture
def conn():
    try:
        c = connect(get_settings().pg_dsn)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable")
    c.execute(f"DROP TABLE IF EXISTS {TABLE}")
    c.commit()
    ensure_schema(c, DIM, table=TABLE)
    yield c
    c.rollback()
    c.execute(f"DROP TABLE IF EXISTS {TABLE}")
    c.commit()
    c.close()


class FakeEmbed:
    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, texts):
        self.calls.extend(texts)
        return np.array([[len(t), 1, 0, 0] for t in texts], dtype=np.float32)


def _doc(sid, text, idx=0):
    return Document("review", sid, idx, text, {"k": sid})


def _sync(conn, docs, embed, **kw):
    return sync_source(conn, "review", docs, embed, table=TABLE, **kw)


def test_insert_then_rerun_embeds_nothing(conn):
    embed = FakeEmbed()
    docs = [_doc("a", "one"), _doc("b", "two")]
    first = _sync(conn, docs, embed)
    second = _sync(conn, docs, embed)
    assert (first.embedded, second.embedded, second.unchanged) == (2, 0, 2)
    assert embed.calls == ["one", "two"]


def test_changed_text_is_reembedded(conn):
    embed = FakeEmbed()
    _sync(conn, [_doc("a", "one")], embed)
    result = _sync(conn, [_doc("a", "one, edited")], embed)
    assert result.embedded == 1
    row = conn.execute(f"SELECT content, embedding FROM {TABLE}").fetchone()
    assert row[0] == "one, edited"
    assert row[1].to_list()[0] == len("one, edited")


def test_prune_deletes_missing_docs_only_when_asked(conn):
    embed = FakeEmbed()
    _sync(conn, [_doc("a", "one"), _doc("b", "two")], embed)
    kept = _sync(conn, [_doc("a", "one")], embed, prune=False)
    assert kept.deleted == 0
    pruned = _sync(conn, [_doc("a", "one")], embed)
    assert pruned.deleted == 1
    assert conn.execute(f"SELECT source_id FROM {TABLE}").fetchall() == [("a",)]


def test_other_sources_untouched(conn):
    embed = FakeEmbed()
    sync_source(conn, "knowledge", [Document("knowledge", "m.md", 0, "x")], embed, table=TABLE)
    _sync(conn, [], embed)
    assert conn.execute(f"SELECT count(*) FROM {TABLE}").fetchone() == (1,)


def test_wrong_source_rejected(conn):
    with pytest.raises(ValueError):
        sync_source(conn, "knowledge", [_doc("a", "one")], FakeEmbed(), table=TABLE)


def test_dimension_change_fails_clearly(conn):
    with pytest.raises(RuntimeError, match="vector\\(4\\)"):
        ensure_schema(conn, 8, table=TABLE)


def test_invalid_table_name():
    with pytest.raises(ValueError):
        sync_source(None, "review", [], FakeEmbed(), table="x; DROP TABLE y")
