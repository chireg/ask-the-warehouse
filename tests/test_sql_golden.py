"""Golden-set checks (parse, guard, DuckDB round-trip) and scripts/eval_sql.py with FakeLLM."""

import importlib.util
import json
from pathlib import Path

import pytest

from warehouse_agent.llm import FakeLLM, LLMError
from warehouse_agent.sql.compare import results_match
from warehouse_agent.sql.executor import execute_readonly
from warehouse_agent.sql.guard import validate_sql
from warehouse_agent.sql.tool import SqlTool

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "eval" / "sql_golden.jsonl"
DB = ROOT / "data" / "warehouse.duckdb"
KEYS = {"id", "question", "sql", "ordered", "compare_columns"}

QUESTIONS = [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]


def test_golden_file_shape():
    assert len(QUESTIONS) == 20
    assert len({q["id"] for q in QUESTIONS}) == 20
    for q in QUESTIONS:
        assert set(q) == KEYS


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_reference_passes_guard(q):
    validate_sql(q["sql"], 200)


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_compare_columns_in_sql(q):
    for c in q["compare_columns"] or []:
        assert c in q["sql"]


@pytest.mark.skipif(not DB.exists(), reason="data/warehouse.duckdb missing")
@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_guard_regeneration_preserves_results(q):
    raw = execute_readonly(DB, q["sql"], max_rows=200, timeout_seconds=30)
    guarded = execute_readonly(DB, validate_sql(q["sql"], 200).sql, max_rows=200, timeout_seconds=30)
    assert raw.error is None and guarded.error is None
    ok, why = results_match(
        raw.columns, raw.rows, guarded.columns, guarded.rows,
        ordered=q["ordered"], compare_columns=q["compare_columns"],
    )
    assert ok, why


# ---- scripts/eval_sql.py with FakeLLM (no network, no model loads) ----

def _load_script():
    spec = importlib.util.spec_from_file_location("eval_sql", ROOT / "scripts" / "eval_sql.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eval_sql = _load_script()
needs_db = pytest.mark.skipif(not DB.exists(), reason="data/warehouse.duckdb missing")


def _tool(responses, max_repairs=1):
    return SqlTool(DB, FakeLLM(responses), None, max_repairs=max_repairs)


def _run(tool, ids, **kw):
    lines: list[str] = []
    qs = eval_sql.select_questions(QUESTIONS, ids, None)
    res = eval_sql.run_eval(tool, qs, out=lines.append, sleep=lambda s: None, **kw)
    return res, lines


def test_select_questions():
    assert [q["id"] for q in eval_sql.select_questions(QUESTIONS, None, 3)] == ["q01", "q02", "q03"]
    assert [q["id"] for q in eval_sql.select_questions(QUESTIONS, "q07,q12", None)] == ["q07", "q12"]
    with pytest.raises(SystemExit):
        eval_sql.select_questions(QUESTIONS, "q99", None)


def test_percentile95():
    assert eval_sql.percentile95([]) == 0.0
    assert eval_sql.percentile95([2.0]) == 2.0
    assert eval_sql.percentile95(list(map(float, range(1, 21)))) > 18


@needs_db
def test_eval_pass_and_fail_with_fake_llm():
    q19 = next(q for q in QUESTIONS if q["id"] == "q19")
    # Questions run in file order: q02 (invalid SQL, then a wrong repair), then q19 (right).
    tool = _tool([{"sql": "SELECT nope FROM orders"}, {"sql": "SELECT 1 AS x"}, {"sql": q19["sql"], "notes": "n"}])
    res, lines = _run(tool, "q02,q19", delay=5.0, show_sql=True)
    assert [r["ok"] for r in res["rows"]] == [False, True]
    assert res["rows"][0]["calls"] == 2  # one repair
    assert res["counter"].calls == 3
    assert any(l.startswith("q19  PASS") for l in lines)
    assert any(l.startswith("q02  FAIL") for l in lines)
    out: list[str] = []
    eval_sql.print_summary(res, "fake", "fake", 1, 2, out=out.append)
    text = "\n".join(out)
    assert "| fake / fake | 2 | 1/2 (50%)" in text
    assert "LLM calls made: 3 (max possible 4)" in text
    assert "Tokens: not reported" in text


@needs_db
def test_eval_stops_on_rate_limit():
    tool = _tool([LLMError("rate_limit", "daily quota")])
    res, lines = _run(tool, "q01,q02,q03")
    assert res["stopped_early"]
    assert len(res["rows"]) == 1
    assert len(tool.llm.inner.calls) == 1


@needs_db
def test_dry_run_makes_no_llm_calls():
    fake = FakeLLM([])
    tool = SqlTool(DB, fake, None)
    lines: list[str] = []
    assert eval_sql.dry_run(tool, QUESTIONS, 1, out=lines.append) == 0
    assert fake.calls == []
    assert "LLM calls made: 0" in lines[-1]
