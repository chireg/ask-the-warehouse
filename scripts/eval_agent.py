"""Phase 4 agent evaluation on eval/agent_golden.jsonl.

    uv run python scripts/eval_agent.py --dry-run           # validate golden file, print call budget, no LLM
    uv run python scripts/eval_agent.py --route-only        # planner only: 1 LLM call per question (20 total)
    uv run python scripts/eval_agent.py --ids a01,a07       # subset, full agent
    uv run python scripts/eval_agent.py --max-calls 60      # stop before a question that could exceed 60 calls
    uv run python scripts/eval_agent.py --delay 5 --show    # pause between questions; print answers
    uv run python scripts/eval_agent.py --tracing langfuse --run-name nightly   # traces and scores in Langfuse
    uv run python scripts/eval_agent.py --tracing none --no-log                 # no Langfuse, no JSONL log

Calls the LLM chosen by LLM_PROVIDER: at most AGENT_MAX_LLM_CALLS per question (1 with --route-only).
A rate_limit error stops the run early with partial results. LLM_PROVIDER=anthropic is refused
unless --allow-paid is given.

Each case is traced as its own Langfuse trace (trace id = the agent run id), tagged "eval",
"case:<id>" and "run:<run name>", in session <run name>. Scores (eval_passed, each *_ok check,
eval_llm_calls, eval_retry_wait_s) go to that trace unless --no-scores is given. The JSONL log
defaults to EVAL_RUNS_DIR/<run name>.jsonl; --no-log disables it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

from warehouse_agent.agent.agent import Agent
from warehouse_agent.agent.langfuse_tracer import build_tracer
from warehouse_agent.agent.scoring import load_cases, score_case, score_route, summarize
from warehouse_agent.config import get_settings

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_FILE = ROOT / "eval" / "agent_golden.jsonl"

# Expected LLM calls per question on the preferred route (plan section 1.4).
_EXPECTED_CALLS = {"none": 1, "retrieval": 2, "sql": 3, "both": 3}
_CHECKS = ("route_ok", "status_ok", "cite_ok", "numbers_ok", "keywords_ok",
           "forbid_ok", "language_ok", "calls_ok")  # fmt: skip


def select_cases(cases: list[dict], ids: str | None, limit: int | None) -> list[dict]:
    if ids:
        wanted = [i.strip() for i in ids.split(",") if i.strip()]
        unknown = [i for i in wanted if i not in {c["id"] for c in cases}]
        if unknown:
            raise SystemExit(f"unknown case ids: {', '.join(unknown)}")
        cases = [c for c in cases if c["id"] in wanted]
    return cases[:limit] if limit is not None else cases


def paid_guard(settings, allow_paid: bool) -> None:
    """Refuse the paid provider unless explicitly allowed (exit status 2)."""
    if settings.llm_provider == "anthropic" and not allow_paid:
        print("Refusing to run: LLM_PROVIDER=anthropic is a paid provider. "
              "Pass --allow-paid to proceed, or set LLM_PROVIDER=gemini.", file=sys.stderr)
        raise SystemExit(2)


def _rate_limited(error: str | None, call_errors: list[str | None]) -> bool:
    return "rate_limit" in (error or "") or any("rate_limit" in (e or "") for e in call_errors)


def _summarize_route(scores: list[dict]) -> dict:
    n = len(scores)
    if not n:
        return {"n": 0}
    lat = [s["elapsed_s"] for s in scores]
    return {
        "n": n,
        "route_accuracy": sum(s["route_ok"] for s in scores) / n,
        "route_exact_accuracy": sum(s["route_exact"] for s in scores) / n,
        "mean_calls": sum(s["llm_calls"] for s in scores) / n,
        "max_calls": max(s["llm_calls"] for s in scores),
        "total_input_tokens": sum(s["input_tokens"] for s in scores),
        "total_output_tokens": sum(s["output_tokens"] for s in scores),
        "latency_median_s": statistics.median(lat),
    }


class _RunIdTracer:
    """Forwards every tracer event to `inner` and remembers the run id of the last start_run.

    plan_only does not return its run id, so this is how route-only scores find their trace.
    """

    def __init__(self, inner: Any):
        self._inner = inner
        self.run_id: str | None = None

    def start_run(self, run_id, question, metadata) -> None:
        self.run_id = run_id
        self._inner.start_run(run_id, question, metadata)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def push_case_scores(sink: Any, trace_id: str, score: dict) -> int:
    """Push one case's scores to its trace. Returns the number of scores written."""
    failed = next((k for k in _CHECKS if k in score and not score[k]), None)
    sink.score(trace_id, "eval_passed", bool(score["passed"]), data_type="BOOLEAN",
               comment=failed)
    n = 1
    for k in _CHECKS:
        if k in score:
            sink.score(trace_id, k, bool(score[k]), data_type="BOOLEAN")
            n += 1
    sink.score(trace_id, "eval_llm_calls", float(score["llm_calls"]))
    sink.score(trace_id, "eval_retry_wait_s", score.get("retry_wait_ms", 0.0) / 1000.0)
    return n + 2


def run_eval(
    agent: Agent,
    cases: list[dict],
    *,
    route_only: bool = False,
    max_calls: int = 60,
    delay: float = 0.0,
    show: bool = False,
    log=None,
    out=print,
    sleep=time.sleep,
    warmup_s: float | None = None,
    tracer=None,
    run_name: str = "",
    score_sink=None,
) -> dict:
    """Run the cases through the agent (or only its planner) and score them.

    With `tracer`, each case gets its own bound trace. With `score_sink` (normally the same
    tracer), each traced case's scores are pushed to that trace.
    """
    per_question_max = 1 if route_only else agent.config.max_llm_calls
    scores: list[dict] = []
    calls_used = 0
    stopped_early = False
    traces = 0
    scores_pushed = 0
    for n, case in enumerate(cases):
        if calls_used + per_question_max > max_calls:
            out(f"\nStopping before {case['id']}: {calls_used} calls used, a question may use "
                f"{per_question_max}, --max-calls is {max_calls}.")
            stopped_early = True
            break
        history = case["history"]
        limited = False
        t = None
        if tracer is not None:
            t = tracer.bind(
                trace_name=f"eval/{case['id']}",
                session_id=run_name,
                tags=["eval", f"case:{case['id']}", f"run:{run_name}"],
                metadata={"case_id": case["id"], "eval_run": run_name,
                          "expected_routes": ",".join(case["routes"])},
            )
        trace_id: str | None = None
        if route_only:
            cap = _RunIdTracer(t) if t is not None else None
            t0 = time.perf_counter()
            plan, calls, warnings = agent.plan_only(case["question"], _turns(history), tracer=cap)
            trace_id = cap.run_id if cap is not None else None
            route = plan.route if plan else None
            score = {
                "id": case["id"],
                **score_route(case, route),
                "route": route,
                "status": "planned" if plan else "error",
                "llm_calls": len(calls),
                "llm_retries": sum(c.retries for c in calls),
                "retry_wait_ms": sum(c.retry_wait_ms for c in calls),
                "input_tokens": sum(c.input_tokens or 0 for c in calls),
                "output_tokens": sum(c.output_tokens or 0 for c in calls),
                "elapsed_s": time.perf_counter() - t0,
            }
            score["passed"] = score["route_ok"]
            limited = _rate_limited(" ".join(warnings), [c.error for c in calls])
            detail = "" if plan else "; ".join(warnings)[:120]
            text = f"{plan.reply or plan.standalone_question}" if plan else ""
        else:
            result = agent.ask(case["question"], _turns(history), tracer=t)
            trace_id = result.run_id if t is not None else None
            score = score_case(case, result)
            score.update(route=result.route, status=result.status, llm_retries=result.llm_retries)
            limited = _rate_limited(result.error, [c.error for c in result.calls])
            detail = (result.error or "")[:120] if result.status == "error" else ""
            text = result.answer
        calls_used += score["llm_calls"]
        scores.append(score)
        if trace_id is not None:
            traces += 1
            if score_sink is not None:
                scores_pushed += push_case_scores(score_sink, trace_id, score)

        failed = next((k for k in _CHECKS if k in score and not score[k]), "")
        line = (f"{case['id']} {'PASS' if score['passed'] else 'FAIL'} route={score['route']} "
                f"status={score['status']} calls={score['llm_calls']} retries={score['llm_retries']} "
                f"{score['elapsed_s']:.1f}s {failed} {detail}").rstrip()
        if score["llm_retries"] and score.get("retry_reasons"):
            line += f" [{','.join(score['retry_reasons'])}]"
        out(line)
        if log is not None:
            record = {"run_name": run_name, "trace_id": trace_id, "case": case, "score": score,
                      "warmup_s": warmup_s}
            if route_only:
                record.update(plan=plan.to_dict() if plan else None, warnings=warnings)
            else:
                record["result"] = result.to_dict()
            print(json.dumps(record, ensure_ascii=False), file=log, flush=True)
        if show and text:
            out("      " + text.replace("\n", "\n      "))
        if limited:
            out("\nRate limit / quota error: stopping early with partial results.")
            stopped_early = True
            break
        if delay > 0 and n < len(cases) - 1:
            sleep(delay)

    return {
        "scores": scores,
        "summary": _summarize_route(scores) if route_only else summarize(scores),
        "calls_used": calls_used,
        "stopped_early": stopped_early,
        "warmup_s": warmup_s,
        "traces": traces,
        "scores_pushed": scores_pushed,
    }


def _turns(history: list[dict]):
    from warehouse_agent.agent.types import Turn

    return [Turn(h["question"], h["answer"]) for h in history]


def print_summary(result: dict, total: int, route_only: bool, out=print) -> None:
    s = result["summary"]
    if not s.get("n"):
        out("\nNo questions run.")
    else:
        out("\n| Metric | Value |")
        out("|---|---|")
        out(f"| Questions run | {s['n']} of {total} |")
        out(f"| Route accuracy (any accepted route) | {s['route_accuracy']:.0%} |")
        out(f"| Exact route (preferred) | {s['route_exact_accuracy']:.0%} |")
        if not route_only:
            out(f"| Pass rate | {s['pass_rate']:.0%} |")
        out(f"| Calls per question (mean / max) | {s['mean_calls']:.2f} / {s['max_calls']} |")
        out(f"| Tokens in / out | {s['total_input_tokens']} / {s['total_output_tokens']} |")
        if not route_only:
            out(f"| Unknown-ref rate | {s['unknown_refs_share']:.0%} |")
            out(f"| Uncited rate | {s['uncited_share']:.0%} |")
            out(f"| Latency median / p95 (s) | {s['latency_median_s']:.1f} / {s['latency_p95_s']:.1f} |")
        else:
            out(f"| Latency median (s) | {s['latency_median_s']:.1f} |")
        if result.get("warmup_s") is not None:
            out(f"| Warm-up (excluded from latency) | {result['warmup_s']:.1f} s |")
        if s.get("retries_by_reason"):
            out("| Retries by reason | " + ", ".join(f"{k}: {v}" for k, v in s["retries_by_reason"].items()) + " |")
        if s.get("retry_wait_s", 0.0):
            out(f"| Retry wait total | {s['retry_wait_s']:.1f} s |")
        failed = [x for x in result["scores"] if not x["passed"]]
        if failed:
            out("\nFailed: " + ", ".join(x["id"] for x in failed))
    tokens = (f"{s.get('total_input_tokens', 0)} input, {s.get('total_output_tokens', 0)} output"
              if s.get("total_input_tokens") or s.get("total_output_tokens") else "not reported")
    out(f"\nTokens: {tokens}")
    out(f"LLM calls made: {result['calls_used']}")
    if result["stopped_early"]:
        out(f"Run stopped early after {s.get('n', 0)} of {total} questions.")


def dry_run(cases: list[dict], cap: int, out=print) -> int:
    expected = sum(_EXPECTED_CALLS[c["routes"][0]] for c in cases)
    out(f"Golden file OK: {len(cases)} questions")
    out(f"Expected LLM calls (preferred routes): {expected}")
    out(f"Worst case: {len(cases)} * {cap} = {len(cases) * cap}")
    out(f"Route-only run: {len(cases)} calls")
    out("LLM calls made: 0")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=None, help="only the first N questions")
    p.add_argument("--ids", default=None, help="comma-separated case ids, e.g. a01,a07")
    p.add_argument("--route-only", action="store_true", help="planner only: 1 LLM call per question")
    p.add_argument("--max-calls", type=int, default=60,
                   help="stop before a question that could push total LLM calls past this (default 60)")
    p.add_argument("--delay", type=float, default=5.0, help="seconds between questions (default 5.0)")
    p.add_argument("--show", action="store_true", help="print each answer (or plan text with --route-only)")
    p.add_argument("--dry-run", action="store_true", help="no LLM: validate golden file, print call budget")
    p.add_argument("--tracing", choices=["langfuse", "none"], default=None,
                   help="Langfuse tracing per case (default: TRACING from settings)")
    p.add_argument("--run-name", default=None,
                   help="run name: Langfuse session and default log file name (default eval-YYYYmmdd-HHMMSS)")
    p.add_argument("--no-scores", action="store_true", help="do not push scores to Langfuse")
    log_group = p.add_mutually_exclusive_group()
    log_group.add_argument("--log", type=Path,
                           help="append case, score and agent output to this JSONL file "
                                "(default: EVAL_RUNS_DIR/<run name>.jsonl)")
    log_group.add_argument("--no-log", action="store_true", help="do not write a JSONL log file")
    p.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=None,
                   help="load models before timing questions (default: AGENT_WARMUP)")
    p.add_argument("--allow-paid", action="store_true", help="allow LLM_PROVIDER=anthropic (paid)")
    args = p.parse_args(argv)

    try:
        cases = select_cases(load_cases(GOLDEN_FILE), args.ids, args.limit)
    except ValueError as e:
        raise SystemExit(f"golden file invalid: {e}") from e
    s = get_settings()
    if args.dry_run:
        return dry_run(cases, s.agent_max_llm_calls)
    paid_guard(s, args.allow_paid)

    s2 = s.model_copy(update={"tracing": args.tracing or s.tracing})
    run_name = args.run_name or datetime.now().strftime("eval-%Y%m%d-%H%M%S")
    if args.no_log:
        log_path = None
    else:
        log_path = args.log or (s2.eval_runs_dir / f"{run_name}.jsonl")
        log_path.parent.mkdir(parents=True, exist_ok=True)
    tracer = None if s2.tracing == "none" else build_tracer(s2)  # per-case bind() adds the "eval" tag
    score_sink = None if (tracer is None or args.no_scores) else tracer

    model = s2.gemini_model if s2.llm_provider == "gemini" else s2.anthropic_model
    per_q = 1 if args.route_only else s2.agent_max_llm_calls
    worst = len(cases) * per_q
    print(f"provider={s2.llm_provider} model={model} mode={'route-only' if args.route_only else 'full'}")
    print(f"questions={len(cases)} max possible LLM calls = {len(cases)} * {per_q} = {worst}; "
          f"--max-calls={args.max_calls} (run stops before exceeding it)")
    print(f"run={run_name} tracing={'langfuse' if tracer is not None else 'off'}"
          f"{' (scores off)' if tracer is not None and score_sink is None else ''}")
    print(f"log={log_path if log_path is not None else 'off'}\n")

    warm = s2.agent_warmup if args.warmup is None else args.warmup
    agent = Agent.from_settings(s2, tracer=tracer)
    try:
        for w in agent.warnings:
            print(f"warning: {w}")
        warmup_s = None
        if warm and args.route_only:
            print("warm-up skipped (planner only)")
        elif warm:
            w = agent.warmup()
            warmup_s = w["ms"] / 1000
            status = "ok" if w["ok"] else f"failed: {w['error']}"
            print(f"Warm-up: {warmup_s:.1f} s ({status}; excluded from question latency)")
        with (log_path.open("a", encoding="utf-8") if log_path is not None else nullcontext()) as log:
            result = run_eval(agent, cases, route_only=args.route_only, max_calls=args.max_calls,
                              delay=args.delay, show=args.show, log=log, warmup_s=warmup_s,
                              tracer=tracer, run_name=run_name, score_sink=score_sink)
        print_summary(result, len(cases), args.route_only)
        if tracer is not None:
            tracer.flush(s2.langfuse_shutdown_timeout_seconds)
            print(f"Langfuse: {result['traces']} traces, {result['scores_pushed']} scores "
                  f"(session {run_name})")
        else:
            print("Langfuse: tracing off")
        if log_path is not None:
            print(f"Log: {log_path}")
    finally:
        agent.close()
        if tracer is not None:
            tracer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
