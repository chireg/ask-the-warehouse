"""RAGAS-lite judge over stored `eval_agent --log` JSONL files. The agent is never re-run.

    uv run python scripts/eval_ragas.py --from-log eval/runs/RUN.jsonl --dry-run   # 0 LLM calls
    uv run python scripts/eval_ragas.py --from-log A.jsonl --from-log B.jsonl       # merge logs
    uv run python scripts/eval_ragas.py --from-log RUN.jsonl --ids a01,a07 --limit 2
    uv run python scripts/eval_ragas.py --from-log RUN.jsonl --metrics faithfulness,answer_relevancy
    uv run python scripts/eval_ragas.py --from-log RUN.jsonl --max-calls 40 --delay 4 \
        --push-scores --out eval/runs/ragas-RUN.jsonl
    uv run python scripts/eval_ragas.py ... --no-cache

Live calls use the judge model from EVAL_JUDGE_MODEL (Gemini key required). --dry-run never
builds GeminiLLM or Embedder. Cached judge responses cost 0 calls. A rate_limit error stops
the run early with partial results.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from warehouse_agent.agent.langfuse_tracer import build_tracer
from warehouse_agent.agent.scoring import load_cases
from warehouse_agent.config import Settings, get_settings
from warehouse_agent.judge.cache import JudgeCache
from warehouse_agent.judge.runner import METRICS, RagasJudge, run_judge
from warehouse_agent.judge.samples import JudgeSample, samples_from_log
from warehouse_agent.llm import FakeLLM

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_FILE = ROOT / "eval" / "agent_golden.jsonl"


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.3f}"


def parse_metrics(raw: str) -> tuple[str, ...]:
    """Comma-separated metric names, in METRICS order; unknown names are an error."""
    wanted = [m.strip() for m in raw.split(",") if m.strip()]
    unknown = [m for m in wanted if m not in METRICS]
    if unknown or not wanted:
        raise ValueError(f"unknown metrics: {', '.join(unknown) or raw!r} "
                         f"(choose from {', '.join(METRICS)})")
    return tuple(m for m in METRICS if m in wanted)


def select_samples(
    samples: list[JudgeSample], known: set[str], ids: str | None, limit: int | None
) -> list[JudgeSample]:
    if ids:
        wanted = [i.strip() for i in ids.split(",") if i.strip()]
        unknown = [i for i in wanted if i not in known]
        if unknown:
            raise SystemExit(f"unknown case ids: {', '.join(unknown)}")
        samples = [s for s in samples if s.id in wanted]
    return samples[:limit] if limit is not None else samples


def _dry_run_judge(s: Settings, metrics: tuple[str, ...], use_cache: bool) -> RagasJudge:
    """A judge for cache keys only: no GeminiLLM, no Embedder, never called."""
    return RagasJudge(
        FakeLLM([]),
        None,
        cache=JudgeCache(s.eval_judge_cache_dir if use_cache else None),
        model_id=s.eval_judge_model,
        metrics=metrics,
        n_questions=s.eval_judge_questions,
        max_claims=s.eval_judge_max_claims,
        max_tokens=s.eval_judge_max_tokens,
    )


def print_header(judge, samples, skipped, logs, max_calls: int, out=print) -> tuple[int, int]:
    needed = sum(judge.calls_needed(s) for s in samples)
    uncached = sum(judge.uncached_calls(s) for s in samples)
    out(f"judge model: {judge.model_id}")
    out(f"metrics: {', '.join(judge.metrics)}")
    out(f"logs: {', '.join(str(p) for p in logs)}")
    out(f"eligible: {len(samples)} (skipped: {len(skipped)})")
    for msg in skipped:
        out(f"  {msg}")
    out(f"calls needed: {needed} (before cache)")
    out(f"calls needed after cache hits: {uncached}")
    out(f"--max-calls: {max_calls}")
    return needed, uncached


def push_scores(tracer, scores) -> int:
    n = 0
    for sc in scores:
        for m in METRICS:
            value = getattr(sc, m)
            if value is None or not sc.trace_id:
                continue
            tracer.score(sc.trace_id, f"ragas_{m}", value, comment=f"ragas-lite {m} (eval_ragas)")
            n += 1
    tracer.flush()
    return n


def print_summary(result: dict, out=print) -> None:
    s = result["summary"]
    out("\n| Metric | Mean | n |")
    out("|---|---|---|")
    for m in METRICS:
        out(f"| {m} | {_fmt(s[m]['mean'])} | {s[m]['n']} |")
    out(f"\nSamples: {s['samples']}, with errors: {s['samples_with_errors']}")
    out(f"Tokens: {s['input_tokens']} input, {s['output_tokens']} output")
    out(f"Cache hits: {result['cache_hits']}")
    out(f"LLM calls made: {result['calls_used']}")
    if result["stopped_early"]:
        out("Run stopped early with partial results.")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from-log", type=Path, action="append", required=True,
                   help="eval_agent --log JSONL file; repeat to merge (last record per id wins)")
    p.add_argument("--ids", default=None, help="comma-separated case ids, e.g. a01,a07")
    p.add_argument("--limit", type=int, default=None, help="only the first N eligible samples")
    p.add_argument("--metrics", default=",".join(METRICS),
                   help=f"comma-separated subset of: {', '.join(METRICS)}")
    p.add_argument("--max-calls", type=int, default=None,
                   help="live call cap (default EVAL_JUDGE_MAX_CALLS)")
    p.add_argument("--delay", type=float, default=None,
                   help="seconds between samples (default EVAL_JUDGE_DELAY_SECONDS)")
    p.add_argument("--dry-run", action="store_true",
                   help="count eligible samples and calls needed; makes no LLM calls")
    p.add_argument("--no-cache", action="store_true", help="ignore and do not write the judge cache")
    p.add_argument("--push-scores", action="store_true",
                   help="push ragas_* NUMERIC scores to Langfuse on each sample's trace")
    p.add_argument("--trace-judge", action="store_true",
                   help="send judge generations to Langfuse (default off)")
    p.add_argument("--out", type=Path, default=None,
                   help="per-sample JSONL output (default EVAL_RUNS_DIR/ragas-<log>-<timestamp>.jsonl)")
    args = p.parse_args(argv)

    try:
        metrics = parse_metrics(args.metrics)
    except ValueError as e:
        p.error(str(e))
    for path in args.from_log:
        if not Path(path).is_file():
            raise SystemExit(f"log not found: {path}")
    try:
        cases = load_cases(GOLDEN_FILE)
    except ValueError as e:
        raise SystemExit(f"golden file invalid: {e}") from e
    references = {c["id"]: c.get("reference") for c in cases}

    s = get_settings()
    all_samples, skipped = samples_from_log(args.from_log, references)
    known = {x.id for x in all_samples} | {m.split(":", 1)[0] for m in skipped}
    samples = select_samples(all_samples, known, args.ids, args.limit)
    max_calls = args.max_calls if args.max_calls is not None else s.eval_judge_max_calls
    delay = args.delay if args.delay is not None else s.eval_judge_delay_seconds

    if args.dry_run:
        judge = _dry_run_judge(s, metrics, use_cache=not args.no_cache)
        _, uncached = print_header(judge, samples, skipped, args.from_log, max_calls)
        if uncached > max_calls:
            print(f"note: {uncached} calls needed exceeds --max-calls {max_calls}; "
                  "a live run would stop early")
        print("LLM calls made: 0")
        return 0

    key = s.gemini_api_key.get_secret_value() if s.gemini_api_key else None
    if not key:
        raise SystemExit("GEMINI_API_KEY not set; the judge needs it. Use --dry-run to count calls.")

    judge = RagasJudge.from_settings(s, metrics=metrics, use_cache=not args.no_cache)
    print_header(judge, samples, skipped, args.from_log, max_calls)

    # --push-scores / --trace-judge imply Langfuse even when TRACING=none in .env.
    tracer = (
        build_tracer(s.model_copy(update={"tracing": "langfuse"}), tags=("ragas",))
        if (args.push_scores or args.trace_judge)
        else None
    )
    if (args.push_scores or args.trace_judge) and tracer is None:
        print("warning: Langfuse tracer unavailable; continuing without Langfuse")

    out_path = args.out or (
        s.eval_runs_dir / f"ragas-{Path(args.from_log[0]).stem}-"
        f"{datetime.now().strftime('%Y%m%d-%H%M%S')}.jsonl"
    )
    try:
        result = run_judge(
            judge,
            samples,
            max_calls=max_calls,
            delay=delay,
            tracer=tracer if args.trace_judge else None,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for sc in result["scores"]:
                f.write(json.dumps(sc.to_dict(), ensure_ascii=False) + "\n")
        print(f"\nWrote {len(result['scores'])} samples to {out_path}")
        if tracer is not None and args.push_scores:
            n = push_scores(tracer, result["scores"])
            print(f"Pushed {n} ragas scores to Langfuse")
    finally:
        if tracer is not None:
            tracer.close()
    print_summary(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
