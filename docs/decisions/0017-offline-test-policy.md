# 0017. Offline test policy: no network, no real LLM, no model loading; fakes instead

- Status: Accepted (2026-12-11)
- Phase: all  ·  Sources: [AGENTS.md (Project rules)](../../AGENTS.md), `tests/agent_fakes.py`, `tests/langfuse_fakes.py`, `tests/judge_fakes.py`, `src/warehouse_agent/llm.py` (`FakeLLM`), [Phase 6 plan §1.4](../plans/phase6-observability-eval.md), [PROGRESS §3a, §8](../PROGRESS.md)

## Context

The app is cost-sensitive and its default LLM is a free tier with small daily quotas
(AGENTS.md). The Anthropic account has no credits and must never be called live. Several
agents and models work on the repo in turn, so the test suite has to run anywhere, quickly and
at no cost. Loading the e5 embedder and the reranker takes seconds (9.3 s cold, PROGRESS §6).

## Options considered

| Option | For | Against |
|---|---|---|
| Fakes for every outside service; no network, no LLM, no model loading | Free, fast, repeatable. Safe for any agent to run. | Live behaviour is not covered by tests. |
| Live tests against Gemini, Postgres and Langfuse | Test real behaviour. | Spend free quota, fail when a service is down, and cannot run in a fresh clone. |

## Decision

Tests never call a real LLM, never use the network and never load models (AGENTS.md). They use
these fakes:

- `FakeLLM` (`llm.py`) and the helpers in `tests/agent_fakes.py` (`FakeRetriever`, `FakeSql`,
  `make_review`, `make_doc`, `sql_ok`, `plan_json`);
- `tests/langfuse_fakes.py`: `FakeLangfuse` and `FakeObservation` record a call tree, and
  `fake_propagate` stands in for the SDK context manager;
- `tests/judge_fakes.py`: `FakeEmbedder`, `make_sample` and judge JSON helpers.

One test uses the real Langfuse SDK offline: `test_real_sdk_offline_export` passes its own tracer
provider and an in-memory span exporter, so no server is involved (Phase 6 plan §1.4).
`import warehouse_agent.agent` must not import `langfuse`.

## Consequences

- Positive: the suite is free and offline. It stood at 629 passed at the Phase 6 commit
  (PROGRESS §8).
- Negative / accepted costs: live behaviour is checked only by manual, budgeted runs, which
  need the user's approval and use free-tier quota. A passing suite does not show that Gemini,
  Gemma, Postgres or Langfuse still behave as the fakes assume. Fakes can drift from the real
  services.
- Measured outcome: Phase 6 live runs on day 1 used 55 flash-lite and 37 Gemma calls, all
  outside the test suite (PROGRESS §3a, T12). See [results.md](../results.md).

## Revisit when

A service the fakes imitate changes its API, or a bug reaches a live run that a test with a
real service would have caught. Then add a small opt-in live smoke test, off by default.
