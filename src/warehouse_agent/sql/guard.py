"""Static checks on LLM-written SQL: one read-only SELECT over the warehouse tables, with a row cap.

The query is parsed with sqlglot, checked, and regenerated; the regenerated SQL is what runs, so
there is no parser differential between sqlglot and DuckDB. This is the first of two layers: the
executor also runs it on a read-only connection with external access disabled.

sqlglot 30.40.0 probe results (read="duckdb"), recorded because the plan's step 6/7 depend on them:
- The FROM clause lives under args["from_"] (not "from").
- Table functions are NOT a separate node type. read_csv(...) is Table(this=ReadCSV), range(10) is
  Table(this=GenerateSeries), glob/query/duckdb_settings are Table(this=Anonymous), and
  FROM 'x.csv' is Table(this=Identifier 'x.csv'). So "Table.this must be an Identifier" rejects
  the functions, and the table allowlist rejects the quoted path.
- Scalar read_text/getenv/current_setting are Anonymous (read_csv is ReadCSV, sql_name READ_CSV).
- PRAGMA -> Pragma, INSTALL -> Install, ATTACH -> Attach, SET -> Set, COPY -> Copy,
  DESCRIBE -> Describe, LOAD and CALL -> Command (fallback, with a logged warning),
  EXPORT DATABASE -> ParseError. SELECT ... INTO parses as Select with an Into node.
- "?" and "$1" are Placeholder nodes. UNION with LIMIT parses as Union with args["limit"].
- A trailing semicolon gives one statement (no None entry seen, but None entries are dropped anyway).
"""

from collections.abc import Collection
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

from warehouse_agent import warehouse

ALLOWED_TABLES: frozenset[str] = frozenset(t.name for t in warehouse.TABLES)

ALLOWED_ROOTS = tuple(
    getattr(exp, n) for n in ("Select", "Union", "Intersect", "Except", "SetOperation") if hasattr(exp, n)
)
_FORBIDDEN_NAMES = (
    "Insert Update Delete Merge Create Drop Alter Copy Command Set Pragma Use Transaction Commit "
    "Rollback Into Placeholder Parameter Attach Detach Install Load Export Describe Declare Execute"
).split()
FORBIDDEN = tuple(getattr(exp, n) for n in _FORBIDDEN_NAMES if hasattr(exp, n))
DENY_PREFIXES = (
    "read_", "parquet_", "sniff_", "duckdb_", "pragma_", "iceberg_", "delta_", "sqlite_",
    "postgres_", "mysql_", "http_",
)  # fmt: skip
DENY_NAMES = frozenset(
    {"glob", "query", "query_table", "getenv", "current_setting", "load_aws_credentials",
     "json_execute_serialized_sql"}
)  # fmt: skip


class SqlValidationError(ValueError):
    """The SQL was rejected. The message is written so the LLM can repair from it."""


@dataclass(frozen=True)
class GuardedSql:
    sql: str  # SQL to execute, regenerated after LIMIT enforcement
    tables: tuple[str, ...]  # sorted warehouse tables referenced (lower-case)
    limit_injected: int | None  # the LIMIT we set (max_rows + 1), or None if the user's was kept


def _fail(msg: str):
    raise SqlValidationError(msg)


def _source_ok(src: exp.Expression) -> bool:
    if isinstance(src, exp.Table):
        return isinstance(src.this, exp.Identifier)
    if isinstance(src, exp.Lateral):
        return isinstance(src.this, exp.Subquery)
    return isinstance(src, (exp.Subquery, exp.Values, exp.Unnest))


def validate_sql(
    sql: str, max_rows: int, allowed_tables: Collection[str] = ALLOWED_TABLES
) -> GuardedSql:
    sql = (sql or "").strip()
    if not sql:
        _fail("empty SQL")
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except (ParseError, TokenError) as e:
        first = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
        _fail(f"could not parse SQL: {first}. Use standard SQL that DuckDB accepts.")
    if len(statements) != 1:
        _fail(f"exactly one statement is allowed, got {len(statements)}")

    root = statements[0]
    while isinstance(root, (exp.Subquery, exp.Paren)):
        root = root.this
    if not isinstance(root, ALLOWED_ROOTS):
        _fail(f"only SELECT queries are allowed (got {type(root).__name__})")

    bad = root.find(*FORBIDDEN)
    if bad is not None:
        _fail(f"{type(bad).__name__} is not allowed")

    for node in root.find_all(exp.From, exp.Join):
        src = node.this
        if not _source_ok(src):
            _fail(f"table functions and file reads are not allowed: {src.sql(dialect='duckdb')[:80]}")

    allowed = {t.lower() for t in allowed_tables}
    ctes = {c.alias_or_name.lower() for c in root.find_all(exp.CTE)}
    used: set[str] = set()
    for t in root.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier):
            _fail(f"table functions and file reads are not allowed: {t.sql(dialect='duckdb')[:80]}")
        if t.args.get("catalog") or (t.db and t.db.lower() != "main"):
            _fail(f"only tables in the warehouse are allowed: {t.sql(dialect='duckdb')}")
        name = t.name.lower()
        if t.db:  # main.<cte> is not a CTE reference
            if name not in allowed:
                _fail(f"unknown table '{t.name}'. Allowed tables: {', '.join(sorted(allowed))}")
        elif name not in allowed and name not in ctes:
            _fail(f"unknown table '{t.name}'. Allowed tables: {', '.join(sorted(allowed))}")
        if name in allowed:
            used.add(name)

    for f in root.find_all(exp.Func):
        fname = (f.name if isinstance(f, exp.Anonymous) else f.sql_name()).lower()
        if fname.startswith(DENY_PREFIXES) or fname in DENY_NAMES:
            _fail(f"function {fname} is not allowed")

    lim = root.args.get("limit")
    n = lim.expression if lim is not None else None
    keep = isinstance(n, exp.Literal) and n.is_int and int(n.this) <= max_rows
    injected = None
    if not keep:
        injected = max_rows + 1
        root.set("limit", exp.Limit(expression=exp.Literal.number(injected)))

    return GuardedSql(root.sql(dialect="duckdb"), tuple(sorted(used)), injected)
