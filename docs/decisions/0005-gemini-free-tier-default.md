# 0005. Gemini free tier (`gemini-3.5-flash-lite`) by default; Anthropic path tested only with fakes and needs `--allow-paid`

- Status: Accepted (2026-12-11)
- Phase: 3 (provider switch in commit `b6ccf13`, before Phase 2)  ·  Sources: commit `b6ccf13`; `docs/PROGRESS.md` §6; `README.md` (Text-to-SQL, LLM cost); `docs/plans/phase3-text-to-sql.md` §3.1 and §3.8; `docs/plans/phase4-agent.md` §3 item 12; `AGENTS.md`; `src/warehouse_agent/config.py`; `scripts/ask.py`; `scripts/eval_agent.py`; `scripts/eval_sql.py`

## Context

The app is cost-sensitive (`AGENTS.md`). The Anthropic account has Workload Identity Federation
set up, but it has no credits (`docs/PROGRESS.md` §6). Commit `b6ccf13` made the provider
configurable and defaulted to `gemini-3.5-flash`. That model allows only 20 requests per day per
model on the free tier (`docs/PROGRESS.md` §6), which is too few for this app (`README.md`). An
earlier text-to-SQL run on it passed 4 of 4 questions before the daily quota ran out.

## Options considered

| Option | For | Against |
|---|---|---|
| Gemini free tier, `gemini-3.5-flash-lite` | No cost. Enough quota for the Phase 6 runs: 55 flash-lite calls on one day with no daily quota hit (`docs/PROGRESS.md` §3a T12) | Exact daily limit unknown. Google may use free-tier prompts (Phase 3 §3.1) |
| Gemini free tier, `gemini-3.5-flash` | Larger model | 20 requests/day per model. Too few. Switched away from it |
| Anthropic (Claude) as the default | Account already federated; code path exists | No credits. Every call would be paid. Not usable live |

## Decision

Default `LLM_PROVIDER=gemini` with `GEMINI_MODEL=gemini-3.5-flash-lite`. Keep the Anthropic path in
code, test it only with fakes, and refuse it in `scripts/ask.py`, `scripts/eval_agent.py` and `scripts/eval_sql.py`
unless `--allow-paid` is passed.

## Consequences

- Positive: running and evaluating the app costs $0 (Phase 6 used 92 live calls, 55 flash-lite and
  37 Gemma, all on the free tier; `docs/PROGRESS.md` §3a T12 and session log). The wrapper
  honours Gemini's `retryDelay` on 429, and a used-up daily quota fails fast.
- Negative / accepted costs:
  - The exact daily limit of `gemini-3.5-flash-lite` is unknown. `docs/PROGRESS.md` says to check
    it in AI Studio. Whether retried 429s count against the quota is also unknown
    (`docs/plans/phase4-agent.md` §1.5).
  - Data goes to Google. A prompt holds the schema, the knowledge docs and the question. From
    Phase 4 on it also holds up to 20 SQL rows and up to 8 reviews at 300 chars each
    ([0010](0010-bounded-fenced-evidence.md)). Google may use free-tier prompts to improve its products.
  - The Anthropic path has never run live. Its behaviour is checked by unit tests with fakes only,
    so it can break unnoticed.
  - `--allow-paid` guards all three live scripts: `ask.py`, `eval_agent.py` and `eval_sql.py`.
    The `eval_sql.py` guard was added late in Phase 7 (3 tests in `tests/test_eval_sql_guard.py`).
    Other scripts make no LLM calls except `eval_ragas.py`, which uses only Gemma and has no paid path.
- Measured outcome: all eval numbers in [../results.md](../results.md) were taken on
  `gemini-3.5-flash-lite` (and Gemma for the judge, see [0015](0015-gemma-judge.md)).

## Revisit when

The flash-lite daily quota binds, or the user adds Anthropic credits. Check the
quota in AI Studio first. Any live Anthropic run needs the user's approval and `--allow-paid`.
