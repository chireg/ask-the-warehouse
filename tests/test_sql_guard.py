import pytest
import sqlglot

from warehouse_agent.sql.guard import ALLOWED_TABLES, SqlValidationError, validate_sql

MAX = 200

ACCEPTED = [
    "SELECT count(*) FROM orders",
    "select * from ORDERS",
    'SELECT * FROM "orders"',
    "SELECT * FROM main.orders",
    "SELECT 1",
    "SELECT 1;",
    "WITH x AS (SELECT order_id FROM orders) SELECT count(*) FROM x",
    "WITH read_csv AS (SELECT 1 AS a) SELECT a FROM read_csv",
    "SELECT order_id FROM orders UNION ALL SELECT order_id FROM order_items",
    "SELECT * FROM orders o JOIN customers c USING (customer_id) WHERE c.customer_state = 'SP'",
    "SELECT * FROM orders WHERE order_id IN "
    "(SELECT order_id FROM order_reviews WHERE review_score = 1)",
    "SELECT date_trunc('month', order_purchase_timestamp) AS m, count(*) FROM orders "
    "GROUP BY 1 ORDER BY 1",
    "SELECT * FROM (VALUES (1), (2)) v(x)",
]


@pytest.mark.parametrize("sql", ACCEPTED)
def test_accepted(sql):
    g = validate_sql(sql, MAX)
    assert len(sqlglot.parse(g.sql, read="duckdb")) == 1


def test_tables_reported():
    sql = "SELECT * FROM orders o JOIN customers c USING (customer_id)"
    assert validate_sql(sql, MAX).tables == ("customers", "orders")


def test_allowed_tables_are_the_warehouse_tables():
    assert len(ALLOWED_TABLES) == 9 and "orders" in ALLOWED_TABLES


REJECTED = [
    ("", "empty"),
    ("   ", "empty"),
    ("SELECT 1; SELECT 2", "exactly one statement"),
    ("SELECT * FROM orders WHERE (", "could not parse"),
    ("SELEC * FRM orders", "only SELECT"),  # sqlglot parses this leniently as an alias: still rejected
    ("DROP TABLE orders", "only SELECT"),
    ("DELETE FROM orders", "only SELECT"),
    ("INSERT INTO orders VALUES (1)", "only SELECT"),
    ("UPDATE orders SET order_status = 'x'", "only SELECT"),
    ("CREATE TABLE t AS SELECT 1", "only SELECT"),
    ("ALTER TABLE orders ADD COLUMN x INT", "only SELECT"),
    ("PRAGMA version", "only SELECT"),
    ("ATTACH 'x.db' AS x", "only SELECT"),
    ("COPY orders TO 'x.csv'", "only SELECT"),
    ("EXPORT DATABASE 'x'", "could not parse"),  # sqlglot has no EXPORT parser: still rejected
    ("INSTALL httpfs", "only SELECT"),
    ("LOAD httpfs", "only SELECT"),
    ("SET threads = 1", "only SELECT"),
    ("CALL pragma_version()", "only SELECT"),
    ("DESCRIBE orders", "only SELECT"),
    ("SELECT * FROM read_csv('data/raw/olist_orders_dataset.csv')", "not allowed"),
    ("SELECT * FROM read_csv_auto('x')", "not allowed"),
    ("SELECT * FROM read_parquet('s3://b/x.parquet')", "not allowed"),
    ("SELECT * FROM glob('*')", "not allowed"),
    ("SELECT * FROM range(10)", "not allowed"),
    ("SELECT * FROM query('select 1')", "not allowed"),
    ("SELECT * FROM duckdb_settings()", "not allowed"),
    ("SELECT * FROM orders, read_csv('x')", "not allowed"),
    ("SELECT * FROM orders o JOIN read_csv('a') USING (a)", "not allowed"),
    ("SELECT * FROM 'data/raw/olist_orders_dataset.csv'", "unknown table"),
    ("SELECT * FROM information_schema.tables", "only tables in the warehouse"),
    ("SELECT * FROM other_db.orders", "only tables in the warehouse"),
    ("SELECT * FROM a.b.orders", "only tables in the warehouse"),
    ("SELECT * FROM main.not_a_table", "unknown table"),
    ("SELECT read_text('README.md')", "function"),
    ("SELECT getenv('HOME')", "function"),
    ("SELECT current_setting('memory_limit')", "function"),
    ("SELECT * FROM orders WHERE order_id = (SELECT read_text('x'))", "function"),
    ("WITH x AS (SELECT * FROM read_csv('a.csv')) SELECT * FROM x", "not allowed"),
    ("SELECT * FROM orders WHERE order_id IN (SELECT * FROM read_json('x'))", "not allowed"),
    ("SELECT * INTO new_table FROM orders", "not allowed"),
    ("SELECT * FROM orders WHERE order_id = ?", "not allowed"),
    ("SELECT * FROM orders WHERE order_id = $1", "not allowed"),
]


@pytest.mark.parametrize(("sql", "reason"), REJECTED)
def test_rejected(sql, reason):
    with pytest.raises(SqlValidationError) as exc:
        validate_sql(sql, MAX)
    assert reason in str(exc.value)


def test_unknown_table_lists_allowed_tables():
    with pytest.raises(SqlValidationError) as exc:
        validate_sql("SELECT * FROM secret_table", MAX)
    assert "unknown table 'secret_table'" in str(exc.value)
    assert "orders" in str(exc.value)


def _limit(sql: str):
    return sqlglot.parse_one(sql, read="duckdb").args["limit"].expression


def test_no_limit_gets_one_injected():
    g = validate_sql("SELECT * FROM orders", MAX)
    assert g.limit_injected == 201 and _limit(g.sql).this == "201"


def test_small_limit_kept():
    g = validate_sql("SELECT * FROM orders LIMIT 10", MAX)
    assert g.limit_injected is None and _limit(g.sql).this == "10"


def test_large_limit_clamped():
    g = validate_sql("SELECT * FROM orders LIMIT 5000", MAX)
    assert g.limit_injected == 201 and _limit(g.sql).this == "201"


def test_offset_survives():
    g = validate_sql("SELECT * FROM orders LIMIT 10 OFFSET 5", MAX)
    tree = sqlglot.parse_one(g.sql, read="duckdb")
    assert _limit(g.sql).this == "10" and tree.args["offset"] is not None


def test_non_literal_limit_replaced():
    g = validate_sql("SELECT * FROM orders LIMIT (SELECT 5)", MAX)
    assert g.limit_injected == 201 and _limit(g.sql).this == "201"


def test_union_limit_on_root():
    g = validate_sql("SELECT order_id FROM orders UNION SELECT order_id FROM order_items", MAX)
    assert g.limit_injected == 201 and _limit(g.sql).this == "201"
    assert len(sqlglot.parse(g.sql, read="duckdb")) == 1


def test_limit_follows_max_rows():
    assert validate_sql("SELECT * FROM orders", 2).limit_injected == 3
