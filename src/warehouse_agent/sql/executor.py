"""Run already-validated SQL against DuckDB inside a locked-down, read-only sandbox.

This module does no validation. The guard decides what may run; the sandbox below is the
second wall, so it must hold even for SQL the guard would reject: read-only file, no file
or network access, no extension loading, settings locked, memory capped, hard time limit.
"""

import threading
import time
import uuid
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import duckdb

GUARD_CONFIG: dict[str, Any] = {
    "enable_external_access": False,
    "autoinstall_known_extensions": False,
    "autoload_known_extensions": False,
    "allow_community_extensions": False,
    "python_enable_replacements": False,
    # Lock last so nothing can flip the settings above; DuckDB ignores dict order.
    "lock_configuration": True,
}


def connect_readonly(
    db_path: Path, memory_limit: str = "2GB", threads: int | None = None
) -> duckdb.DuckDBPyConnection:
    config: dict[str, Any] = {**GUARD_CONFIG, "memory_limit": memory_limit}
    if threads:
        config["threads"] = threads
    return duckdb.connect(str(db_path), read_only=True, config=config)


@dataclass
class ExecResult:
    columns: list[str]
    rows: list[list]  # JSON-safe, at most max_rows
    truncated: bool
    elapsed_ms: float
    error: str | None = None
    error_kind: Literal["execution", "timeout"] | None = None


def to_jsonable(v: Any) -> Any:
    """Convert a DuckDB value into something json.dumps accepts."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if v == v and v not in (float("inf"), float("-inf")) else None
    if isinstance(v, Decimal):
        return to_jsonable(float(v))
    if isinstance(v, (datetime, date, dtime)):
        return v.isoformat()
    if isinstance(v, timedelta):
        return v.total_seconds()
    if isinstance(v, (bytes, bytearray)):
        return bytes(v).hex()
    if isinstance(v, uuid.UUID):
        return str(v)
    if isinstance(v, (list, tuple)):
        return [to_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): to_jsonable(x) for k, x in v.items()}
    return str(v)


def execute_readonly(
    db_path: Path,
    sql: str,
    *,
    max_rows: int,
    timeout_seconds: float,
    memory_limit: str = "2GB",
) -> ExecResult:
    """Run `sql` in the sandbox. Never raises; failures come back in the result."""
    start = time.perf_counter()

    def elapsed() -> float:
        return (time.perf_counter() - start) * 1000

    def failure(message: str, kind: Literal["execution", "timeout"]) -> ExecResult:
        return ExecResult([], [], False, elapsed(), message, kind)

    # A fresh connection per call needs no locking and is safe across threads.
    try:
        conn = connect_readonly(db_path, memory_limit)
    except Exception as e:  # missing file, lock held by a writer, bad setting
        return failure(f"{type(e).__name__}: {str(e)[:500]}", "execution")

    timer = threading.Timer(timeout_seconds, conn.interrupt)
    timer.daemon = True
    timer.start()
    try:
        cur = conn.execute(sql)
        columns = [d[0] for d in cur.description or []]
        raw = cur.fetchmany(max_rows + 1)
    except duckdb.InterruptException:
        return failure(
            f"query exceeded the {timeout_seconds:g}s time limit; "
            "simplify it or aggregate earlier",
            "timeout",
        )
    except Exception as e:
        return failure(f"{type(e).__name__}: {str(e)[:500]}", "execution")
    finally:
        timer.cancel()
        conn.close()

    try:
        rows = [[to_jsonable(v) for v in r] for r in raw[:max_rows]]
    except Exception as e:
        return failure(f"{type(e).__name__}: {str(e)[:500]}", "execution")
    return ExecResult(columns, rows, len(raw) > max_rows, elapsed())
