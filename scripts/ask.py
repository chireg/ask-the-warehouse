"""Ask the agent one question.

    uv run python scripts/ask.py "What is the late delivery rate?"
    uv run python scripts/ask.py "Why do customers complain about delivery?" --evidence
    uv run python scripts/ask.py "How many orders?" --json

Uses at most AGENT_MAX_LLM_CALLS LLM calls. LLM_PROVIDER=anthropic is refused unless --allow-paid.
"""

from __future__ import annotations

import argparse
import json
import sys

from warehouse_agent.agent.agent import Agent
from warehouse_agent.config import get_settings


def paid_guard(settings, allow_paid: bool) -> None:
    if settings.llm_provider == "anthropic" and not allow_paid:
        print("Refusing to run: LLM_PROVIDER=anthropic is a paid provider. "
              "Pass --allow-paid to proceed, or set LLM_PROVIDER=gemini.", file=sys.stderr)
        raise SystemExit(2)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question")
    p.add_argument("--json", action="store_true", help="print the full AgentResult as JSON")
    p.add_argument("--evidence", action="store_true", help="also print the evidence the LLM saw")
    p.add_argument("--allow-paid", action="store_true", help="allow LLM_PROVIDER=anthropic (paid)")
    args = p.parse_args(argv)

    s = get_settings()
    paid_guard(s, args.allow_paid)
    model = s.gemini_model if s.llm_provider == "gemini" else s.anthropic_model
    print(f"provider={s.llm_provider} model={model} max LLM calls={s.agent_max_llm_calls}", file=sys.stderr)

    agent = Agent.from_settings(s)
    try:
        r = agent.ask(args.question)
    finally:
        agent.close()

    if args.json:
        print(json.dumps(r.to_dict(), indent=2, ensure_ascii=False, default=str))
        return 0
    print(r.answer)
    if r.citations:
        print("\nCitations:")
        for c in r.citations:
            print(f"  [{c['ref']}] {c['citation']}")
    print(f"\nstatus={r.status} route={r.route} calls={r.llm_calls}/{agent.config.max_llm_calls} "
          f"retries={r.llm_retries} tokens={r.input_tokens} in / {r.output_tokens} out "
          f"{r.elapsed_ms / 1000:.1f}s")
    if r.error:
        print(f"error: {r.error}")
    for w in r.warnings:
        print(f"warning: {w}")
    if args.evidence:
        print("\nEvidence:")
        for e in r.evidence:
            print(f"[{e.ref}] {e.citation}\n{e.text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
