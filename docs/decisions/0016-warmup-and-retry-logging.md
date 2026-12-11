# 0016. Background warm-up of the local models; retry-reason logging with split backoff

- Status: Accepted (2026-12-11)
- Phase: 6  ·  Sources: [PROGRESS §6 (latency profile) and §3a T2, T3](../PROGRESS.md), [Phase 6 plan §0, §1.6, §1.7, §3 Q7 and Q8](../plans/phase6-observability-eval.md), `src/warehouse_agent/api.py`, `src/warehouse_agent/llm.py`, `src/warehouse_agent/config.py`

## Context

A profile of 8 live Gemini calls (2026-12-11, cases a02, a07, a12) showed where time went. The
first search after start-up took 9.3 s, because it loads the embedder and the reranker. A warm
search took 160 ms with rerank and 15 ms without. Warm Gemini calls took 1.0 to 1.3 s each. One
SQL question took 6.6 s because 2 transport retries turned a 1 s call into 6.6 s, and the reason
for the retries was not recorded. So latency came from cold start and retries, not from steady
work (PROGRESS §6).

## Options considered

| Option | For | Against |
|---|---|---|
| Background warm-up in the API lifespan (`AGENT_WARMUP=true`) | The API is ready at once. 0 LLM calls. | The first `/ask` can still wait for the warm-up, because it takes the same lock. |
| Block start-up until warm | Every request is fast. | Readiness is delayed by about 9 s (plan §3 Q8). |
| No warm-up | No code. | The first user question pays 9.3 s. |
| Retry with one backoff for all errors | Simple. | A 429 without a hint is a per-minute limit and a 5xx is usually brief overload, so one base fits neither (plan §1.7). |
| Retry read timeouts | Recovers some failures. | A retry doubles a 60 s wait and may spend quota twice (plan §1.7). |

## Decision

- **Warm-up:** the API starts a daemon thread that builds the agent and calls `warmup()` under
  the agent lock. `/health` stays responsive and reports `warmup` as `pending`, `done`, `failed`
  or `disabled`, plus `warmup_ms`. A failure is logged and does not crash the app. `ask.py` and
  `eval_agent.py` take `--warmup/--no-warmup` and report warm-up time apart from question latency.
- **Retry logging:** each retry records a reason (`http_429`, `http_500`, `http_503`, `http_504`,
  `http_529`, `timeout`, `connection`) and its wait, logged at INFO.
- **Backoff:** 429 from `LLM_RETRY_429_BASE_SECONDS=2.0`; 5xx from `LLM_RETRY_5XX_BASE_SECONDS=0.5`.
  A server `retryDelay` wins over both. Connect errors are retried with the 5xx backoff. Read
  timeouts are not retried (`LLM_RETRY_TIMEOUTS=false`).

## Consequences

- Positive: cold start is hidden when the API runs for a while before the first question. Retry
  reasons show in eval summaries and in Langfuse generation metadata.
- Negative / accepted costs: a question that arrives during warm-up waits for it. A read timeout
  now fails the call instead of retrying. The Anthropic path uses our own retry loop with
  `max_retries=0` in the SDK, and it is tested with fakes only (AGENTS.md).
- Measured outcome: median/p95 latency went from 7.0/16.4 s to 5.0/12.2 s. These are different
  runs, and retry luck is a confounder. In the traced run, retries were `http_503` x5 and
  `http_429` x1, and the maximum latency was 58.2 s from one 429 wait (README). See
  [results.md](../results.md).

## Revisit when

The API is restarted often and the first-question wait matters, or the flash-lite daily quota
binds and the 429 base needs tuning.
