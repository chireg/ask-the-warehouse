"""Tests for sql/compare.py (golden-set result comparison)."""

import datetime as dt
from decimal import Decimal

import pytest

from warehouse_agent.sql.compare import normalize, results_match


def m(ref_cols, ref_rows, got_cols, got_rows, **kw):
    kw.setdefault("ordered", False)
    return results_match(ref_cols, ref_rows, got_cols, got_rows, **kw)


def test_scalar_within_tolerance():
    assert m(["gmv"], [[13494400.74001409]], ["g"], [[13494400.740014]])[0]


def test_scalar_wrong_value():
    ok, why = m(["gmv"], [[13494400.74001409]], ["g"], [[13591643.70]])
    assert not ok and "no result column" in why


def test_int_vs_float():
    assert m(["n"], [[44379]], ["n"], [[44379.0]])[0]


def test_extra_columns_and_reordered():
    ok, _ = m(
        ["payment_type", "payments"],
        [["boleto", 2], ["credit_card", 5]],
        ["n", "type", "extra"],
        [[5, "credit_card", 1], [2, "boleto", 9]],
    )
    assert ok


def test_percent_scale():
    assert m(["r"], [[0.0677]], ["r"], [[6.77]])[0]


def test_ordered_vs_unordered():
    ref = [["AL"], ["MA"]]
    got = [["MA"], ["AL"]]
    assert not m(["s"], ref, ["s"], got, ordered=True)[0]
    assert m(["s"], ref, ["s"], got, ordered=False)[0]


def test_compare_columns_ignores_month_format():
    ref = [["2018-01-01T00:00:00", 7187], ["2018-02-01T00:00:00", 6625]]
    got = [["2018-01", 7187], ["2018-02", 6625]]
    ok, _ = m(["month", "orders"], ref, ["m", "n"], got, ordered=True, compare_columns=["orders"])
    assert ok


def test_row_count_mismatch():
    ok, why = m(["a"], [[1], [2]], ["a"], [[1]])
    assert not ok and "row count" in why


def test_none_handling():
    assert m(["a", "b"], [[None, 1]], ["a", "b"], [[None, 1]])[0]


def test_case_and_whitespace():
    assert m(["s"], [["SP "]], ["s"], [["sp"]])[0]


def test_got_column_not_reused():
    ok, why = m(["a", "b"], [[1, 1]], ["x"], [[1]])
    assert not ok and "no result column" in why


def test_row_pairing_enforced():
    assert not m(["n", "s"], [[1, "x"], [2, "y"]], ["n", "s"], [[1, "y"], [2, "x"]])[0]


def test_unknown_compare_column_raises():
    with pytest.raises(ValueError):
        m(["a"], [[1]], ["a"], [[1]], compare_columns=["zzz"])


def test_normalize_types():
    assert normalize(None) is None
    assert normalize(True) == 1.0
    assert normalize(Decimal("1.5")) == 1.5
    assert normalize(float("nan")) is None
    assert normalize(dt.datetime(2018, 1, 1)) == "2018-01-01"
    assert normalize(dt.datetime(2018, 1, 1, 3, 4)) == "2018-01-01T03:04:00"
    assert normalize(dt.datetime(2018, 1, 1)) == "2018-01-01"
    assert normalize(dt.datetime(2018, 1, 1, 3, 4)) == "2018-01-01t03:04:00" or normalize(
        dt.datetime(2018, 1, 1, 3, 4)
    ).startswith("2018-01-01")
    assert normalize(dt.date(2018, 1, 1)) == "2018-01-01"
