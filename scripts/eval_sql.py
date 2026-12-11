"""Phase 3 text-to-SQL evaluation: execution accuracy on eval/sql_golden.jsonl.

    uv run python scripts/eval_sql.py                    # all 20 questions (20-40 LLM calls)
    uv run python scripts/eval_sql.py --limit 3          # first 3 questions only
    uv run python scripts/eval_sql.py --ids q07,q12 --show-sql
    uv run python scripts/eval_sql.py --delay 10         # slower, for tight free-tier limits
    uv run python scripts/eval_sql.py --dry-run          # no LLM: only check the reference SQL runs

Calls the LLM chosen by LLM_PROVIDER: at most 1 + SQL_MAX_REPAIRS calls per question.
Rate limits (429) are retried with backoff inside the LLM client; a daily-quota error stops the run.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from warehouse_agent.config import get_settings
from warehouse_agent.llm import FakeLLM
from warehouse_agent.sql.compare import results_match
from warehouse_agent.sql.context import disk_source
from warehouse_agent.sql.tool import SqlTool

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_FILE = ROOT / "eval" / "sql_golden.jsonl"


class CountingLLM:
    """Wraps an LLM and totals completed calls and tokens (SqlResult carries no token counts)."""

    def __init__(self, inner):
        self.inner = inner
        self.name = getattr(inner, "name", "llm")
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.token_reports = 0  # responses that reported token usage

    def complete(self, *args, **kwargs):
        resp = self.inner.complete(*args, **kwargs)
        self.calls += 1
        if resp.input_tokens is not None or resp.output_tokens is not None:
            self.token_reports += 1
        self.input_tokens += resp.input_tokens or 0
        self.output_tokens += resp.output_tokens or 0
        return resp


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def select_questions(questions: list[dict], ids: str | None, limit: int | None) -> list[dict]:
    if ids:
        wanted = [i.strip() for i in ids.split(",") if i.strip()]
        known = {q["id"] for q in questions}
        unknown = [i for i in wanted if i not in known]
        if unknown:
            raise SystemExit(f"unknown question ids: {', '.join(unknown)}")
        questions = [q for q in questions if q["id"] in wanted]
    if limit is not None:
        questions = questions[:limit]
    return questions


def indent(text: str, prefix: str = "      ") -> str:
    return "\n".join(prefix + line for line in text.splitlines())


def percentile95(values: list[float]) -> float:
    if len(values) >= 2:
        return statistics.quantiles(values, n=20)[18]
    return values[0] if values else 0.0


def run_eval(
    tool: SqlTool,
    questions: list[dict],
    *,
    delay: float = 0.0,
    show_sql: bool = False,
    out=print,
    sleep=time.sleep,
) -> dict:
    """Run the questions through `tool.ask` and score them against the reference results."""
    counter = None
    if tool.llm is not None:
        counter = tool.llm = CountingLLM(tool.llm)

    out(f"Warming up ({len(questions)} questions)...")
    t0 = time.perf_counter()
    tool.schema_text()
    if tool.knowledge is not None:
        tool.knowledge("warm up", 1)
    out(f"warm-up {time.perf_counter() - t0:.1f}s (not counted)\n")

    rows: list[dict] = []
    stopped_early = False
    for n, q in enumerate(questions):
        ref = tool.run_sql(q["sql"])
        if not ref.ok:
            raise SystemExit(f"{q['id']}: reference SQL failed (golden bug): {ref.error}")
        got = tool.ask(q["question"])
        if got.ok:
            ok, why = results_match(
                ref.columns,
                ref.rows,
                got.columns,
                got.rows,
                ordered=q["ordered"],
                compare_columns=q["compare_columns"],
            )
        else:
            ok, why = False, f"{got.error_kind}: {(got.error or '')[:120]}"
        latency = got.elapsed_ms / 1000
        rows.append(
            {"id": q["id"], "ok": ok, "why": why, "attempts": got.attempts,
             "calls": got.llm_calls, "retries": got.llm_retries, "latency": latency}
        )
        status = "PASS" if ok else "FAIL"
        line = (f"{q['id']}  {status}  attempts={got.attempts} calls={got.llm_calls} "
                f"retries={got.llm_retries}  {latency:.1f}s")
        out(line if ok else f"{line}  {why}")
        if show_sql or not ok:
            out(indent(f"sql: {got.sql}"))
            if got.notes:
                out(indent(f"notes: {got.notes}"))
        if got.error_kind == "llm" and "rate_limit" in (got.error or ""):
            out("\nRate limit / quota error: stopping early with partial results.")
            stopped_early = True
            break
        if delay > 0 and n < len(questions) - 1:
            sleep(delay)

    return {"rows": rows, "counter": counter, "stopped_early": stopped_early}


def print_summary(result: dict, provider: str, model: str, max_repairs: int, total: int, out=print) -> None:
    rows, counter = result["rows"], result["counter"]
    n = len(rows)
    passed = sum(r["ok"] for r in rows)
    lat = [r["latency"] for r in rows]
    calls = sum(r["calls"] for r in rows)
    retries = sum(r["retries"] for r in rows)
    acc = f"{passed}/{n} ({passed / n:.0%})" if n else "n/a"
    mean_attempts = statistics.fmean(r["attempts"] for r in rows) if n else 0.0
    out("\n| Provider / model | Questions | Execution accuracy | Mean attempts | LLM calls | "
        "429 retries | Median latency (s) | p95 latency (s) |")
    out("|---|---|---|---|---|---|---|---|")
    out(f"| {provider} / {model} | {n} | {acc} | {mean_attempts:.2f} | {calls} | {retries} | "
        f"{statistics.median(lat) if lat else 0.0:.1f} | {percentile95(lat):.1f} |")
    failures = [r for r in rows if not r["ok"]]
    if failures:
        out("\nFailures:")
        for r in failures:
            out(f"  {r['id']}: {r['why']}")
    if counter is not None and counter.token_reports:
        out(f"\nTokens: {counter.input_tokens} input, {counter.output_tokens} output")
    else:
        out("\nTokens: not reported")
    out(f"LLM calls made: {counter.calls if counter else 0} "
        f"(max possible {total * (1 + max_repairs)})")
    if result["stopped_early"]:
        out(f"Run stopped early after {n} of {total} questions.")


def paid_guard(settings, allow_paid: bool) -> None:
    """Refuse the paid provider unless explicitly allowed (exit status 2)."""
    if settings.llm_provider == "anthropic" and not allow_paid:
        print("Refusing to run: LLM_PROVIDER=anthropic is a paid provider. "
              "Pass --allow-paid to proceed, or set LLM_PROVIDER=gemini.", file=sys.stderr)
        raise SystemExit(2)


def dry_run(tool: SqlTool, questions: list[dict], max_repairs: int, out=print) -> int:
    """Run only the reference SQL: proves the golden set works, makes no LLM calls."""
    bad = 0
    for q in questions:
        ref = tool.run_sql(q["sql"])
        if ref.ok:
            out(f"{q['id']}  OK    {ref.row_count} rows  {ref.elapsed_ms:.0f}ms")
        else:
            bad += 1
            out(f"{q['id']}  FAIL  {ref.error_kind}: {(ref.error or '')[:120]}")
    out(f"\nDry run: {len(questions) - bad}/{len(questions)} reference queries ran. LLM calls made: 0 "
        f"(a real run would make at most {len(questions) * (1 + max_repairs)}).")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=None, help="only the first N questions")
    p.add_argument("--ids", default=None, help="comma-separated question ids, e.g. q07,q12")
    p.add_argument("--delay", type=float, default=7.0, help="seconds between questions (default 7.0)")
    p.add_argument("--show-sql", action="store_true", help="print generated SQL for every question")
    p.add_argument("--max-repairs", type=int, default=None, help="override SQL_MAX_REPAIRS")
    p.add_argument("--dry-run", action="store_true", help="no LLM: only run the reference SQL")
    p.add_argument("--allow-paid", action="store_true", help="allow LLM_PROVIDER=anthropic (paid)")
    args = p.parse_args(argv)

    questions = select_questions(load_jsonl(GOLDEN_FILE), args.ids, args.limit)
    s = get_settings()
    if args.dry_run:
        # No LLM and no retriever: nothing here can call a provider or load a model.
        tool = SqlTool.from_settings(s, llm=FakeLLM([]), knowledge=disk_source(s.knowledge_dir))
        if args.max_repairs is not None:
            tool.max_repairs = args.max_repairs
        return dry_run(tool, questions, tool.max_repairs)

    paid_guard(s, args.allow_paid)
    tool = SqlTool.from_settings(s)
    try:
        if args.max_repairs is not None:
            tool.max_repairs = args.max_repairs
        model = s.gemini_model if s.llm_provider == "gemini" else s.anthropic_model
        print(f"provider={s.llm_provider} model={model} SQL_KNOWLEDGE={s.sql_knowledge} "
              f"max_repairs={tool.max_repairs}")
        print(f"questions={len(questions)} max possible LLM calls = "
              f"{len(questions)} * (1 + {tool.max_repairs}) = {len(questions) * (1 + tool.max_repairs)}\n")
        result = run_eval(tool, questions, delay=args.delay, show_sql=args.show_sql)
        print_summary(result, s.llm_provider, model, tool.max_repairs, len(questions))
    finally:
        tool.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
