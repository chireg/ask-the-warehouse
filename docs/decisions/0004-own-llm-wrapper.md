# 0004. Own thin LLM wrapper instead of LangChain chat models

- Status: Accepted (2026-12-11)
- Phase: 3  ·  Sources: `docs/plans/phase3-text-to-sql.md` §1.2; `docs/plans/phase4-agent.md` §1.1 points 2 and 3; `src/warehouse_agent/llm.py`

## Context

Phase 3 needed one operation: one structured JSON completion per call. The free tier is small, so
every request and retry has to be counted and capped by code we own (Phase 3 §1.2 reason 5). The
Anthropic path uses Workload Identity Federation: the `anthropic` SDK reads it from the
environment when the client is built with no arguments (Phase 3 §1.2 reason 2). Whether
`langchain_anthropic` can run keyless on that setup was unverified.

## Options considered

| Option | For | Against |
|---|---|---|
| Own `LLM` protocol with `complete(system, prompt, *, schema, max_tokens)` and classes `GeminiLLM`, `AnthropicLLM`, `FakeLLM` | Every request and retry is ours to count. Provider classes accept an injected `client`, so tests never touch the network. Works with the WIF client as built. No langchain provider packages | We write and maintain provider quirks: `thinking_level`, JSON schema, `retryDelay`, refusals, retries |
| LangChain chat models (`langchain-google-genai`, `langchain-anthropic`) | Ready-made provider classes | Counting needs callbacks, and a call cannot be stopped before it is sent (Phase 4 §1.1 point 2). Keyless WIF support was unverified. Extra packages and pins |

## Decision

Use our own thin wrapper in `src/warehouse_agent/llm.py`. LangGraph is used for orchestration in
Phase 4 ([0006](0006-fixed-dag-not-react.md)), but not its LangChain chat models. Nodes are plain Python functions.

## Consequences

- Positive: call counting and caps sit in our code (`BudgetedLLM`, see [0007](0007-llm-call-budget.md)). `FakeLLM`
  makes all tests offline ([0017](0017-offline-test-policy.md)). Phase 4 §1.1 point 3 records that the SQL tool and
  its 95% eval result depend on the wrapper's provider handling.
- Negative / accepted costs:
  - We own the retry and error code. The wrapper grew past the planned size: `llm.py` is 517 lines
    today, including the retry classes and the Gemma compat mode added in Phase 6.
  - `langchain-core` arrives as a transitive dependency of LangGraph anyway
    (`docs/plans/phase4-agent.md` §0), so the dependency saving is only partial. We still do not use
    its chat models.
  - Phase 3 said to re-check `langchain_anthropic` on WIF in Phase 4 before adopting it. No source
    records that check being run.
- Measured outcome: text-to-SQL 19/20 through this wrapper; see [../results.md](../results.md).

## Revisit when

A feature needs LangChain chat models, such as tool-calling loops or provider features that the
wrapper would cost more to rebuild than to adopt. The switching cost is low, because the SQL
tool depends only on `complete()` (Phase 3 §1.2).
