# 0007. Per-question LLM call cap of 4 with one call reserved; no fused plan+SQL call

- Status: Accepted (2026-12-11)
- Phase: 4  ·  Sources: [Phase 4 plan §1.4, §1.5, §3.1, §3.2](../plans/phase4-agent.md), [PROGRESS §3 user decisions and T8 note](../PROGRESS.md), `src/warehouse_agent/agent/budget.py`, `src/warehouse_agent/config.py`, [README Agent section](../../README.md)

## Context

The free-tier daily quota for `gemini-3.5-flash-lite` is unknown (PROGRESS §6). The flash model's
quota is 20 requests per day, so every call matters. The agent can make a planner call, one or two
SQL calls (generation, plus up to `SQL_MAX_REPAIRS`=1 repair) and one answer call. The Phase 4 plan
estimated about 2.6 calls per question on an assumed mix of 40% sql, 25% retrieval, 25% both and 10%
none, with no repair. Phase 3 measured 1.00 mean attempts, so repairs are rare. The question was how
to cap calls, and whether to cut the planner call by fusing it with SQL generation.

## Options considered

Cap values (Phase 4 §1.4), with `reserve=1` on the SQL wrapper:

| Cap | Effect |
|---|---|
| 1 | Only the planner runs |
| 2 | The SQL route cannot generate SQL. The budget error becomes a tool failure and the answer is canned |
| 3 | No room for a SQL repair. A failed SQL gets the canned "tools failed" answer (2 calls) |
| 4 (default) | One SQL repair fits, and one call stays free for the answer |

| Option | For | Against |
|---|---|---|
| Cap 4, `reserve=1` | Allows one repair. The answer call is never starved | Highest cost of the cap choices |
| Cap 3 | Cheaper worst case | No repair room. Phase 3 needed no repair in 20 questions (mean attempts 1.00) |
| Fused plan+SQL call | About 1.9 calls on average instead of about 2.6, and saves about 1.1 s on SQL questions (PROGRESS §7) | Adds about 2k tokens to every planner prompt, including non-SQL routes. Throws away the Phase 3 SQL accuracy result, which must be re-measured |
| Keyword pre-router that skips the planner | Saves a call on obvious cases | Fragile. The plan does not recommend it |

## Decision

`AGENT_MAX_LLM_CALLS=4`, enforced in `BudgetedLLM` before each request is sent. The SQL tool gets its
LLM through `budget.wrap(llm, "sql", reserve=1)`, so a SQL repair can never use the call the answer
step needs. A refused call raises `LLMError("budget", ...)`, and nothing is sent. Do not fuse planning
and SQL generation (user decision, PROGRESS §3).

The budget counts attempts, not completions, because a failed request may still use quota. Transport
retries after a 429 are counted separately as `llm_retries` and do not count against the cap. Whether
rejected 429 attempts count toward Gemini's daily quota is unknown.

## Consequences

- Positive: a question can never exceed the cap. Per-question accounting (calls, tokens, retries) comes for free and feeds the eval and traces.
- Negative / accepted costs:
  - With the cap, an unlucky question that needs a repair uses all 4 calls.
  - Retries are not capped, so wall time and quota use can still grow on a flaky API.
  - The cap does not bound tokens, only calls.
  - The fused option stays unmeasured. It is listed as a possible next step.
- Measured outcome: 47 calls over 20 questions in the full run, 2.35 per question, 3 at most. Below the 2.6 estimate. See [results.md](../results.md).

## Revisit when

The flash-lite daily quota binds, or a user needs lower latency on SQL questions. Then run the fused
plan+SQL experiment and re-measure SQL accuracy first. Phase 4 §3 recommended: ship the default,
measure it, and revisit if the quota binds.
