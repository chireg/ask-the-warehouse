"""Result comparison for the text-to-SQL golden set.

Compares a generated query's result against the reference result by value, ignoring column
names, column order, extra columns and (unless asked) row order.
"""

from __future__ import annotations

import datetime as dt
import math
from decimal import Decimal

_SCALES = (1, 100)  # 100 accepts a percentage where the reference is a fraction


def normalize(v) -> float | str | None:
    """Reduce a cell to float, str or None so values from different sources compare equal."""
    if v is None:
        return None
    if isinstance(v, bool):
        return float(int(v))
    if isinstance(v, (int, float, Decimal)):
        f = float(v)
        return None if math.isnan(f) else f
    if isinstance(v, dt.datetime):
        if v.time() == dt.time(0):
            return v.isoformat()[:10]
        return v.isoformat()
    if isinstance(v, dt.date):
        return v.isoformat()[:10]
    return str(v).strip().casefold()


def _key(x) -> tuple:
    # None first, then numbers, then strings, so mixed columns sort without TypeError.
    if x is None:
        return (-1, 0)
    if isinstance(x, float):
        return (0, x)
    return (1, x)


def _cell_match(r, g, scale: float, rel_tol: float, abs_tol: float) -> bool:
    if isinstance(r, float) and isinstance(g, float):
        return math.isclose(r * scale, g, rel_tol=rel_tol, abs_tol=abs_tol)
    return r == g  # strings and None; a number never equals a string or None


def _column_match(ref: list, got: list, scale: float, ordered: bool, rel_tol: float, abs_tol: float) -> bool:
    if not ordered:
        ref = sorted(ref, key=_key)
        got = sorted(got, key=_key)
    return all(_cell_match(r, g, scale, rel_tol, abs_tol) for r, g in zip(ref, got))


def results_match(
    ref_cols: list[str],
    ref_rows: list[list],
    got_cols: list[str],
    got_rows: list[list],
    *,
    ordered: bool,
    compare_columns: list[str] | None = None,
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-6,
) -> tuple[bool, str]:
    """Return (matches, reason). The reason is empty on a match."""
    if len(got_rows) != len(ref_rows):
        return False, f"row count {len(got_rows)} != {len(ref_rows)}"

    if compare_columns is None:
        ref_idx = list(range(len(ref_cols)))
    else:
        missing = [c for c in compare_columns if c not in ref_cols]
        if missing:
            # A golden-file bug, not a model error.
            raise ValueError(f"compare_columns {missing} not in reference columns {ref_cols}")
        ref_idx = [ref_cols.index(c) for c in compare_columns]

    ref_n = [[normalize(c) for c in row] for row in ref_rows]
    got_n = [[normalize(c) for c in row] for row in got_rows]

    # Greedy column matching: each got column is used at most once.
    used: set[int] = set()
    pairs: list[tuple[int, int]] = []  # (ref index, got index)
    scales: list[int] = []
    for i in ref_idx:
        ref_col = [row[i] for row in ref_n]
        found = None
        for j in range(len(got_cols)):
            if j in used:
                continue
            got_col = [row[j] for row in got_n]
            for scale in _SCALES:
                if _column_match(ref_col, got_col, scale, ordered, rel_tol, abs_tol):
                    found = (j, scale)
                    break
            if found:
                break
        if found is None:
            return False, f"no result column matches reference column '{ref_cols[i]}'"
        used.add(found[0])
        pairs.append((i, found[0]))
        scales.append(found[1])

    # Row-level check: matching columns separately could still pair values from different rows.
    ref_proj = [[row[i] for i, _ in pairs] for row in ref_n]
    got_proj = [[row[j] for _, j in pairs] for row in got_n]
    if not ordered:
        ref_proj.sort(key=lambda r: [_key(x) for x in r])
        got_proj.sort(key=lambda r: [_key(x) for x in r])
    for r_row, g_row in zip(ref_proj, got_proj):
        for r, g, scale in zip(r_row, g_row, scales):
            if not _cell_match(r, g, scale, rel_tol, abs_tol):
                return False, "row values differ"
    return True, ""
