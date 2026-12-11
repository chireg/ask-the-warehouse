# 0015. Gemma 4 31B (`gemma-4-31b-it`) as judge, through the same Gemini key, in compat mode

- Status: Accepted (2026-12-11). Supersedes the "same model as judge" text in Phase 6 plan §1.5 and §3 Q4.
- Phase: 6  ·  Sources: [Phase 6 plan §1.10 and §3](../plans/phase6-observability-eval.md), [PROGRESS §3a](../PROGRESS.md), [README, Answer quality](../../README.md), `src/warehouse_agent/llm.py` (`compat`), `src/warehouse_agent/config.py` (`eval_judge_*`)

## Context

The answer model is `gemini-3.5-flash-lite`. A model that judges its own answers has a
self-preference bias. `gemini-3.5-flash` allows 20 requests a day (PROGRESS §6), too few for the
32 judge calls the plan expected (Phase 6 plan §3 Q4). The user chose Gemma 4 31B as the judge on
2026-12-11 (plan §1.10). It runs on Google's servers with the same API key, and the plan notes
it has its own free daily quota, separate from flash-lite's.

On the Gemini API, Gemma models may reject `system_instruction`, JSON mode / `response_schema`
and `thinking_config` (plan §1.10).

## Options considered

| Option | For | Against |
|---|---|---|
| Same model (`gemini-3.5-flash-lite`) | No new settings. | Self-preference bias. |
| `gemini-3.5-flash` | Not the answer model itself, so less self-bias than flash-lite. | 20 requests per day, too few for 32 calls. |
| `gemma-4-31b-it` through the Gemini key | Different model family, separate quota, no new key. | Slow (over 60 s per call seen). Needs a compat mode. Not a stronger model. |
| Claude through the Anthropic API | None needed here. | The account has no credits and the code path is never called live (AGENTS.md). |

## Decision

Use `gemma-4-31b-it`. `GeminiLLM(compat=True)` sends no `system_instruction`: it prepends the
system text to the prompt. It sends no JSON mode, schema or thinking config. When a schema is
given, it appends one line asking for a JSON object that matches it, and a tolerant parser takes
the first balanced `{...}` after stripping code fences. Judge prompts also state the JSON shape in
words. The judge has its own timeout, `EVAL_JUDGE_TIMEOUT_SECONDS=180`, and an output cap of
`EVAL_JUDGE_MAX_TOKENS=4096`. At 2048, the output was cut off on a question with 9 contexts
(`config.py` comment; README).

## Consequences

- Positive: a different family from the answer model reduces self-preference bias. Day 1 used 37
  Gemma calls with no daily quota hit (PROGRESS §3a T12).
- Negative / accepted costs: a different family reduces the bias but does not remove it. Gemma
  calls can take over 60 s, so a judge run is slow. Without server-side schema enforcement, a
  reply can fail to parse. Invalid output is never cached, and shape validation is the safety net
  (plan §1.10). Gemma's exact free quota is not recorded.
- Measured outcome: 16 samples scored. a11 scored 0 on relevancy because its answer says the
  docs give no reason, which RAGAS treats as noncommittal (README). See
  [results.md](../results.md).

## Revisit when

Google changes the Gemma free quota or compat behaviour, a stronger free judge from another
family is available, or the judge scores must be checked against human labels.
