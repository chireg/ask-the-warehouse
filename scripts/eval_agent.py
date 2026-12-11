"""Phase 4 agent evaluation on eval/agent_golden.jsonl.

    uv run python scripts/eval_agent.py --dry-run           # validate golden file, print call budget, no LLM
    uv run python scripts/eval_agent.py --route-only        # planner only: 1 LLM call per question (20 total)
    uv run python scripts/eval_agent.py --ids a01,a07       # subset, full agent
    uv run python scripts/eval_agent.py --max-calls 60      # stop before a question that could exceed 60 calls
    uv run python scripts/eval_agent.py --delay 5 --show    # pause between questions; print answers

Calls the LLM chosen by LLM_PROVIDER: at most AGENT_MAX_LLM_CALLS per question (1 with --route-only).
A rate_limit error stops the run early with partial results. LLM_PROVIDER=anthropic is refused
unless --allow-paid is given.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from warehouse_agent.agent.agent import Agent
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
) -> dict:
    """Run the cases through the agent (or only its planner) and score them."""
    per_question_max = 1 if route_only else agent.config.max_llm_calls
    scores: list[dict] = []
    calls_used = 0
    stopped_early = False
    for n, case in enumerate(cases):
        if calls_used + per_question_max > max_calls:
            out(f"\nStopping before {case['id']}: {calls_used} calls used, a question may use "
                f"{per_question_max}, --max-calls is {max_calls}.")
            stopped_early = True
            break
        history = case["history"]
        limited = False
        if route_only:
            t0 = time.perf_counter()
            plan, calls, warnings = agent.plan_only(case["question"], _turns(history))
            route = plan.route if plan else None
            score = {
                "id": case["id"],
                **score_route(case, route),
                "route": route,
                "status": "planned" if plan else "error",
                "llm_calls": len(calls),
                "llm_retries": sum(c.retries for c in calls),
                "input_tokens": sum(c.input_tokens or 0 for c in calls),
                "output_tokens": sum(c.output_tokens or 0 for c in calls),
                "elapsed_s": time.perf_counter() - t0,
            }
            score["passed"] = score["route_ok"]
            limited = _rate_limited(" ".join(warnings), [c.error for c in calls])
            detail = "" if plan else "; ".join(warnings)[:120]
            text = f"{plan.reply or plan.standalone_question}" if plan else ""
        else:
            result = agent.ask(case["question"], _turns(history))
            score = score_case(case, result)
            score.update(route=result.route, status=result.status, llm_retries=result.llm_retries)
            limited = _rate_limited(result.error, [c.error for c in result.calls])
            detail = (result.error or "")[:120] if result.status == "error" else ""
            text = result.answer
        calls_used += score["llm_calls"]
        scores.append(score)

        failed = next((k for k in _CHECKS if k in score and not score[k]), "")
        line = (f"{case['id']} {'PASS' if score['passed'] else 'FAIL'} route={score['route']} "
                f"status={score['status']} calls={score['llm_calls']} retries={score['llm_retries']} "
                f"{score['elapsed_s']:.1f}s {failed} {detail}").rstrip()
        out(line)
        if log is not None:
            record = {"case": case, "score": score}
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
    p.add_argument("--log", type=Path, help="append case, score and agent output to a JSONL file")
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

    model = s.gemini_model if s.llm_provider == "gemini" else s.anthropic_model
    per_q = 1 if args.route_only else s.agent_max_llm_calls
    worst = len(cases) * per_q
    print(f"provider={s.llm_provider} model={model} mode={'route-only' if args.route_only else 'full'}")
    print(f"questions={len(cases)} max possible LLM calls = {len(cases)} * {per_q} = {worst}; "
          f"--max-calls={args.max_calls} (run stops before exceeding it)\n")

    agent = Agent.from_settings(s)
    try:
        for w in agent.warnings:
            print(f"warning: {w}")
        with (args.log.open("a", encoding="utf-8") if args.log else nullcontext()) as log:
            result = run_eval(agent, cases, route_only=args.route_only, max_calls=args.max_calls,
                              delay=args.delay, show=args.show, log=log)
        print_summary(result, len(cases), args.route_only)
    finally:
        agent.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
