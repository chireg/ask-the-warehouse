"""Build the DuckDB warehouse from the raw Olist CSVs.

Each CSV becomes one table with a short name (`orders`, `order_items`, ...). The build
writes to a temporary file and swaps it in at the end, so a failed run never leaves a
half-built warehouse behind and re-running is always safe.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

import duckdb


@dataclass(frozen=True)
class TableSpec:
    name: str
    csv: str
    # Columns whose type must not be guessed. Zip code prefixes look numeric but have
    # leading zeros ("01037"), so they stay text.
    types: dict[str, str] = field(default_factory=dict)
    # Fix column names: the raw products file spells "length" as "lenght".
    renames: dict[str, str] = field(default_factory=dict)


TABLES: tuple[TableSpec, ...] = (
    TableSpec("customers", "olist_customers_dataset.csv", {"customer_zip_code_prefix": "VARCHAR"}),
    TableSpec(
        "geolocation", "olist_geolocation_dataset.csv", {"geolocation_zip_code_prefix": "VARCHAR"}
    ),
    TableSpec("orders", "olist_orders_dataset.csv"),
    TableSpec("order_items", "olist_order_items_dataset.csv"),
    TableSpec("order_payments", "olist_order_payments_dataset.csv"),
    TableSpec("order_reviews", "olist_order_reviews_dataset.csv"),
    TableSpec(
        "products",
        "olist_products_dataset.csv",
        renames={
            "product_name_lenght": "product_name_length",
            "product_description_lenght": "product_description_length",
        },
    ),
    TableSpec("sellers", "olist_sellers_dataset.csv", {"seller_zip_code_prefix": "VARCHAR"}),
    TableSpec("category_translation", "product_category_name_translation.csv"),
)


def _quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _load_sql(spec: TableSpec, raw_dir: Path) -> str:
    path = (raw_dir / spec.csv).as_posix()
    options = ["header = true", "sample_size = -1"]  # scan every row before guessing types
    if spec.types:
        pairs = ", ".join(f"{_quote(c)}: {_quote(t)}" for c, t in spec.types.items())
        options.append(f"types = {{{pairs}}}")
    select = "*"
    if spec.renames:
        pairs = ", ".join(f'"{old}" AS "{new}"' for old, new in spec.renames.items())
        select = f"* RENAME ({pairs})"
    return (
        f'CREATE TABLE "{spec.name}" AS '
        f"SELECT {select} FROM read_csv({_quote(path)}, {', '.join(options)})"
    )


def build_warehouse(raw_dir: Path, db_path: Path) -> dict[str, int]:
    """Load every CSV in TABLES into a fresh DuckDB file. Returns row counts per table."""
    missing = [s.csv for s in TABLES if not (raw_dir / s.csv).is_file()]
    if missing:
        raise FileNotFoundError(
            f"missing CSVs in {raw_dir}: {', '.join(missing)}; run scripts/download_data.py"
        )

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_name(db_path.name + ".building")
    for leftover in (tmp_path, tmp_path.with_name(tmp_path.name + ".wal")):
        leftover.unlink(missing_ok=True)

    counts: dict[str, int] = {}
    with duckdb.connect(str(tmp_path)) as conn:
        for spec in TABLES:
            conn.execute(_load_sql(spec, raw_dir))
            counts[spec.name] = conn.execute(f'SELECT count(*) FROM "{spec.name}"').fetchone()[0]

    os.replace(tmp_path, db_path)
    return counts
