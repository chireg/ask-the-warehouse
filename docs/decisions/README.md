# Architecture decision records

Each file records one decision: the constraint, the options, the choice and its costs.
All dates are 2026-12-11, the day the project was built. Numbers come from the sources named in
each ADR header. For eval numbers see [../results.md](../results.md). For the system view see
[../architecture.md](../architecture.md).

## Index

| # | Title | Phase | Status |
|---|---|---|---|
| [0001](0001-duckdb-for-analytics.md) | DuckDB for analytics; Postgres + pgvector only for vectors | 1 | Accepted (rationale retroactive) |
| [0002](0002-local-multilingual-embeddings.md) | Local `multilingual-e5-base` embeddings; reviews stay in Portuguese | 1 | Accepted |
| [0003](0003-vector-plus-rerank-default.md) | Retrieval default is vector + local cross-encoder rerank | 2 | Accepted |
| [0004](0004-own-llm-wrapper.md) | Own thin LLM wrapper instead of LangChain chat models | 3 | Accepted |
| [0005](0005-gemini-free-tier-default.md) | Gemini free tier by default; Anthropic only with fakes and `--allow-paid` | 3 | Accepted |
| [0006](0006-fixed-dag-not-react.md) | Fixed plan-then-execute LangGraph DAG, not a ReAct tool loop | 4 | Accepted |
| [0007](0007-llm-call-budget.md) | Per-question LLM call cap of 4 with `reserve=1`; no fused plan+SQL call | 4 | Accepted |
| [0008](0008-sql-guard-and-sandbox.md) | SQL safety in depth: sqlglot guard plus a sandboxed read-only DuckDB | 3 | Accepted |
| [0009](0009-deterministic-citation-checks.md) | Deterministic citation and number checks that warn, not block | 4 | Accepted |
| [0010](0010-bounded-fenced-evidence.md) | Bounded, fenced evidence | 4 | Accepted |
| [0011](0011-caller-owned-history.md) | Caller-owned conversation history, no checkpointer | 4 | Accepted |
| [0012](0012-single-process-api-localhost.md) | One API process with a lock; everything binds to 127.0.0.1 | 5 | Accepted |
| [0013](0013-langfuse-sdk-v4-server-v3.md) | Langfuse server v3 with SDK v4; tracing off by default | 6 | Accepted |
| [0014](0014-in-house-ragas-lite.md) | In-house RAGAS-lite judge instead of the `ragas` library | 6 | Accepted |
| [0015](0015-gemma-judge.md) | Gemma 4 31B as judge through the Gemini key, in compat mode | 6 | Accepted |
| [0016](0016-warmup-and-retry-logging.md) | Background warm-up and retry-reason logging with split backoff | 6 | Accepted |
| [0017](0017-offline-test-policy.md) | Offline test policy: no network, no real LLM, no model loading | 0-6 | Accepted |
| [0018](0018-chat-display-usd-and-translation.md) | Chat shows USD and English reviews as a display layer; flash-lite translation with prefetch | 7 | Accepted |

## How to add an ADR

1. Copy the template below to `NNNN-kebab-title.md`. Use the next free number.
2. Use only options and reasons that a source records. Name the sources in the header.
3. If the reason was never written down, say "Rationale recorded retroactively" and list only facts
   you can check.
4. List at least two options and at least one negative consequence. Every number needs a source.
5. Add a row to the index above.
6. To replace a decision, write a new ADR and set the old status to `Superseded by NNNN`. Do not
   delete the old file.

## Template

```
# NNNN. <Decision as a short statement>

- Status: Accepted (<date>) | Superseded by NNNN
- Phase: <n>  ·  Sources: <links to plan sections / PROGRESS / README / code paths>

## Context
<3-8 sentences: the constraint that forced a choice. Numbers with sources.>

## Options considered
| Option | For | Against |
|---|---|---|

## Decision
<1-3 sentences.>

## Consequences
- Positive: ...
- Negative / accepted costs: ...
- Measured outcome: <eval number with link to results.md, if any>

## Revisit when
<the concrete trigger>
```
