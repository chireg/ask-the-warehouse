# 0009. Deterministic citation and number checks that warn, not block, with no verifier LLM call

- Status: Accepted (2026-12-11)
- Phase: 4  ·  Sources: [Phase 4 plan §1.7, §3.5](../plans/phase4-agent.md), `src/warehouse_agent/agent/citations.py`, `src/warehouse_agent/agent/numbers.py`, [PROGRESS session log (GMV investigation)](../PROGRESS.md), [README Agent evaluation](../../README.md)

## Context

The answer LLM can invent a source id or a number. The agent needs some check on grounding. Every
extra LLM call costs quota (see [0007](0007-llm-call-budget.md)). The plan states that blocking an
answer would cost a retry call, and that a verifier LLM call would double the cost.

## Options considered

| Option | For | Against |
|---|---|---|
| Deterministic check that only warns | 0 calls. Fast. Citations can be limited to real ids mechanically | Heuristic. Misses some wrong answers |
| Deterministic check that blocks and retries | Bad answers are corrected | Each retry costs a call. Answer latency grows |
| Verifier LLM call | Could catch misstated facts | Doubles the cost |
| No check | Simplest | Invented refs and numbers reach the user |

## Decision

Run `check_answer` after the answer, with no LLM call. It does the following:

- removes refs the model invented (for example `[R9]`) from the text;
- builds `AgentResult.citations` only from refs that tools really returned;
- flags an answer as `uncited` when evidence existed but no valid ref was used;
- lists `unsupported_numbers`: numbers in the answer that match no numeric cell in the SQL evidence or its `row_count`.

`uncited` and `unsupported_numbers` are warnings in `AgentResult.checks` and eval metrics. They do
not block the answer. Number matching parses en and pt formats, ignores integers 0 to 10, years 2000
to 2030 and numbers present in the question, and accepts rounded values within the rounding step of
the evidence value, or the same against the value times 100 for percentages.

## Consequences

- Positive: no extra calls. An answer can only cite ids that tools returned. The eval can score unknown-reference and uncited rates.
- Negative / accepted costs:
  - Grounding is checked, not guaranteed. The model can still misstate a cited fact (Phase 4 §3.5).
  - Locale parsing is heuristic, and rounded numbers can collide with the evidence by chance. Rounding tolerance is intentional.
  - The check only covers numbers against SQL evidence, not review claims.
  - Real example (a14, total GMV): the SQL total reached the model as `1.34944e+07`. In a logged replay the answer gave a figure ending `.00` instead of the real cents, yet passed the eval's numeric check. That check is `numbers_ok` in `agent/scoring.py`: every golden number must match any number in the answer (`matches` in `agent/numbers.py`), within half a unit of the last written decimal, scaled by `million` or `mil`. The answer also gave a rounded amount in millions, and that figure matched the golden total. The root cause was precision loss in `agent/evidence.py`, which is now fixed. The eval check accepts any one matching figure, so a rounded figure let the wrong cents through.
- Measured outcome: unknown-reference and uncited rates were both 0% in the full run (README). Faithfulness measured by the Phase 6 judge was 1.000 on 16 samples. See [results.md](../results.md).

## Revisit when

A wrong number gets past the check in real use, or a cheap verifier becomes available (for example a
local model). Phase 6 faithfulness scores (see [0014](0014-in-house-ragas-lite.md)) are the offline measure.
