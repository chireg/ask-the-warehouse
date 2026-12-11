import json
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest

from warehouse_agent.sql.executor import connect_readonly, execute_readonly, to_jsonable


def run(db, sql, **kw):
    kw.setdefault("max_rows", 200)
    kw.setdefault("timeout_seconds", 5)
    return execute_readonly(db, sql, **kw)


def test_basic_select(warehouse):
    r = run(warehouse, "SELECT order_id, order_purchase_timestamp FROM orders ORDER BY order_id")
    assert r.columns == ["order_id", "order_purchase_timestamp"]
    assert r.rows[0] == ["o1", "2017-10-02T10:56:33"]
    assert r.truncated is False
    assert r.error is None
    json.dumps(r.rows)


def test_truncates_at_max_rows(warehouse):
    r = run(warehouse, "SELECT * FROM orders", max_rows=2)
    assert len(r.rows) == 2
    assert r.truncated is True


def test_exactly_max_rows_not_truncated(warehouse):
    r = run(warehouse, "SELECT * FROM orders", max_rows=3)
    assert len(r.rows) == 3
    assert r.truncated is False


def test_timeout(warehouse):
    r = run(
        warehouse,
        "SELECT count(*) FROM range(100000000000) a",
        max_rows=10,
        timeout_seconds=0.5,
    )
    assert r.error_kind == "timeout"
    assert "time limit" in r.error
    assert r.elapsed_ms < 5000


@pytest.mark.parametrize(
    "sql",
    [
        "CREATE TABLE t (a INT)",
        "SET enable_external_access = true",
        "INSTALL httpfs",
        "ATTACH ':memory:' AS m",
        "COPY orders TO 'out.csv'",
        "DROP TABLE orders",
        "SET lock_configuration = false",
        "SET memory_limit = '100GB'",
    ],
)
def test_sandbox_blocks(warehouse, sql):
    r = run(warehouse, sql)
    assert r.error_kind == "execution"
    assert r.error


def test_external_file_read_blocked(warehouse, raw_dir):
    csv = (raw_dir / "olist_orders_dataset.csv").as_posix()
    r = run(warehouse, f"SELECT * FROM read_csv('{csv}')")
    assert r.error_kind == "execution"
    assert "Permission" in r.error


def test_settings_are_locked_in(warehouse):
    r = run(warehouse, "SELECT current_setting('enable_external_access') AS v")
    assert r.rows == [[False]]


def test_connection_closed_after_timeout(warehouse):
    run(warehouse, "SELECT count(*) FROM range(100000000000) a", timeout_seconds=0.3)
    with duckdb.connect(str(warehouse)) as conn:  # read-write needs no other handle open
        assert conn.execute("SELECT count(*) FROM orders").fetchone()[0] == 3


def test_missing_db(tmp_path):
    r = run(tmp_path / "nope.duckdb", "SELECT 1")
    assert r.error_kind == "execution"


def test_syntax_error(warehouse):
    r = run(warehouse, "SELEC 1")
    assert r.error_kind == "execution"
    assert r.error.startswith("ParserException")


def test_memory_limit_applied(warehouse):
    conn = connect_readonly(warehouse, "256MB")
    try:
        v = conn.execute("SELECT current_setting('memory_limit')").fetchone()[0]
    finally:
        conn.close()
    assert "MiB" in v or "MB" in v


def test_real_warehouse_read_only():
    db = Path(__file__).resolve().parents[1] / "data" / "warehouse.duckdb"
    if not db.exists():
        pytest.skip("data/warehouse.duckdb not built")
    r = run(db, "SELECT count(*) FROM orders")
    assert r.error is None and r.rows[0][0] > 0


def test_to_jsonable():
    assert to_jsonable(Decimal("1.5")) == 1.5
    assert to_jsonable(float("nan")) is None
    assert to_jsonable(float("inf")) is None
    assert to_jsonable(date(2018, 1, 2)) == "2018-01-02"
    assert to_jsonable(timedelta(days=1)) == 86400.0
    assert to_jsonable(b"\x01") == "01"
    assert to_jsonable([1, (Decimal("2"), {"a": date(2018, 1, 2)})]) == [
        1,
        [2.0, {"a": "2018-01-02"}],
    ]
    assert to_jsonable(True) is True
    assert to_jsonable({1}) == "{1}"
