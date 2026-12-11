import duckdb
import pytest

from warehouse_agent.warehouse import TABLES, build_warehouse


def test_builds_every_table_with_row_counts(raw_dir, tmp_path):
    counts = build_warehouse(raw_dir, tmp_path / "w.duckdb")
    assert set(counts) == {t.name for t in TABLES}
    assert counts["orders"] == 3
    assert counts["order_reviews"] == 4  # the multi-line quoted message stays one row


def test_zip_prefixes_keep_leading_zeros(warehouse):
    with duckdb.connect(str(warehouse), read_only=True) as conn:
        assert conn.execute(
            "SELECT customer_zip_code_prefix FROM customers WHERE customer_id = 'c1'"
        ).fetchone() == ("01037",)
        assert conn.execute("SELECT seller_zip_code_prefix FROM sellers LIMIT 1").fetchone() == (
            "01037",
        )


def test_typo_columns_renamed_and_bom_stripped(warehouse):
    with duckdb.connect(str(warehouse), read_only=True) as conn:
        products = {r[0] for r in conn.execute("DESCRIBE products").fetchall()}
        translation = [r[0] for r in conn.execute("DESCRIBE category_translation").fetchall()]
    assert {"product_name_length", "product_description_length"} <= products
    assert "product_name_lenght" not in products
    assert translation[0] == "product_category_name"


def test_timestamps_are_typed(warehouse):
    with duckdb.connect(str(warehouse), read_only=True) as conn:
        types = dict(conn.execute("SELECT column_name, data_type FROM information_schema.columns "
                                  "WHERE table_name = 'orders'").fetchall())
    assert types["order_purchase_timestamp"] == "TIMESTAMP"


def test_rebuild_replaces_file_and_leaves_no_temp(raw_dir, tmp_path):
    db = tmp_path / "w.duckdb"
    build_warehouse(raw_dir, db)
    build_warehouse(raw_dir, db)
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("w.")) == ["w.duckdb"]


def test_missing_csv_raises_before_touching_db(raw_dir, tmp_path):
    (raw_dir / "olist_orders_dataset.csv").unlink()
    with pytest.raises(FileNotFoundError, match="olist_orders_dataset.csv"):
        build_warehouse(raw_dir, tmp_path / "w.duckdb")
    assert not (tmp_path / "w.duckdb").exists()
