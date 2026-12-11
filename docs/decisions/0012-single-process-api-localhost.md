# 0012. One API process serialises agent calls with a lock; everything binds to 127.0.0.1

- Status: Accepted (2026-12-11)
- Phase: 5  ·  Sources: [Phase 4 plan §3 item 10](../plans/phase4-agent.md), [Phase 5 plan](../plans/phase5-web.md), `src/warehouse_agent/api.py` (`threading.Lock`), `docker-compose.yml` (ports), [README, Browser chat and API](../../README.md)

## Context

The agent shares objects between questions. The `Retriever` holds one psycopg connection, and
the embedding and reranker models run on MPS. The Phase 4 plan says psycopg 3 serialises access
across threads, and that sentence-transformers "is not guaranteed thread-safe on MPS". It
concluded that Phase 5 should serialise agent calls with a lock or a worker, or use one Agent
per worker. Per-question state (budget, tracer) already lives in a per-run `Runtime` context,
so it is not shared.

The service is a local demo with one user. The data includes customer review text, and the
Langfuse stack and Postgres have dev-only default passwords (`docker-compose.yml` header).

## Options considered

| Option | For | Against |
|---|---|---|
| One process, one lazily built agent, a `threading.Lock` around init and `ask` | Safe with the shared connection and MPS models. One copy of the models in memory. Simple. | Requests are handled one at a time. A slow question blocks the next one. |
| Several workers, one Agent each | Parallel requests. | Each worker loads its own e5 and reranker models. The Phase 2 plan (§3 risk 1) notes memory is tight, with 16 GB shared with Docker. |
| No lock, rely on library thread safety | Parallel requests, no code. | Thread safety on MPS is not guaranteed. A failure would be hard to reproduce. |
| Bind to all interfaces so other machines can use it | Reachable from other devices. | The API has no authentication (`api.py`), and the docker-compose header says nothing should be reachable from the network. |

## Decision

Run one uvicorn worker (`--workers 1`). `api.py` builds the agent on first use and holds a
`threading.Lock` around agent construction and every `ask`. The API, the chat UI and every
Docker port bind to `127.0.0.1`.

## Consequences

- Positive: no concurrent use of the psycopg connection or the MPS models. The warm-up thread
  takes the same lock, so it cannot race a request ([ADR-0016](0016-warmup-and-retry-logging.md)).
  Nothing is reachable from the local network.
- Negative / accepted costs: throughput is one question at a time. The service has no
  authentication, so it must not be exposed. Running several workers would load the models
  once per worker and would need a new decision.
- Measured outcome: concurrent requests are covered by fake-based tests (Phase 5 plan,
  Wave 1 item 1). No load test was run, so no throughput number is recorded.

## Revisit when

More than one user needs the API at once, or the API must be reachable from another machine.
Then add authentication and decide between a worker pool and one Agent per worker.
