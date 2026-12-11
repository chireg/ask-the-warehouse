# 0013. Langfuse: self-hosted server v3 with Python SDK v4; tracing off by default and never on the critical path

- Status: Accepted (2026-12-11)
- Phase: 6  ·  Sources: [Phase 6 plan §0, §1.1, §1.3, §3](../plans/phase6-observability-eval.md), [PROGRESS §3a](../PROGRESS.md), `src/warehouse_agent/agent/langfuse_tracer.py`, `docker-compose.yml`, `pyproject.toml`

## Context

Phase 6 needed traces of every question and eval case. The Langfuse server in
`docker-compose.yml` is pinned to `langfuse/langfuse:3`. The running server reported version
3.227.1. PyPI latest was `langfuse` 5.3.0. The Phase 6 plan reads the official compatibility
matrix this way: SDK v5 needs a self-hosted server at 4.59.0 or newer, and SDK v4 needs 3.63.0
or newer. The Langfuse docs say to stay on SDK v4 when self-hosting v3. The latest v4 was
4.18.0 (2026-10-14).

Tracing also runs inside the answer path. A slow or dead Langfuse must not delay or break an
answer.

## Options considered

| Option | For | Against |
|---|---|---|
| SDK v4 (`langfuse>=4.18,<5`) on the existing v3 server | Works with the running server. Same OTel model and `start_observation` / `propagate_attributes` API as v5, so a later move is mostly a version bump (plan §1.1). | v4 is the older line. |
| Upgrade the server to v4 and use SDK v5 | Newest SDK. | A major infrastructure migration (ClickHouse schema, new services) with no benefit for the phase (plan §1.1). |
| SDK v3 | None recorded. | Deprecated (plan §1.1). |

## Decision

Pin `langfuse>=4.18,<5` against the self-hosted v3 server. `TRACING` defaults to `none` in
code, so tests and fresh clones do nothing. All tracer calls are in-memory and swallowed on
error. A 0.5 s start-up probe disables tracing for the process if Langfuse is unreachable.
Flush and close are bounded by `LANGFUSE_SHUTDOWN_TIMEOUT_SECONDS` (default 5 s). No
`auth_check()` runs in the request path.

User decision 2026-12-11 (Phase 7 plan §6, Q5): do not upgrade the server or SDK in Phase 7.

## Consequences

- Positive: tracing cannot block an answer. With Langfuse stopped, an answer took 1.4 s and the
  process exited 2 s after starting (README, Tracing). Trace id equals the agent `run_id`, so
  scores can be pushed later from a stored eval log.
- Negative / accepted costs: the project stays on the older SDK line. The v3 server and the v4
  SDK are both behind the latest versions. The tracer defers `route:` and `status:` tags to the
  end of the run, because the plan expected the v3 server to merge tags from any span of a trace
  but left that to be checked live. The live check was done in Phase 6 (PROGRESS §3a T12): the
  trace for A1, read through the Langfuse public API, had the tags `agent`, `cli`, `route:sql` and
  `status:answered`, so the end-of-run tags merge on server v3.
- Negative: one extra service stack to run (web, worker, Postgres, ClickHouse, Redis, MinIO).
- Measured outcome: see [results.md](../results.md) for the traced run. The tracer has 24 tests,
  including one offline export with the real SDK (PROGRESS T8).

## Revisit when

A feature that needs Langfuse server 4.59 or newer is wanted, or SDK v4 stops getting fixes.
Then upgrade the server to v4 and move to SDK v5 together.
