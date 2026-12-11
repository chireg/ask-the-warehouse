# 0001. DuckDB for analytics; Postgres + pgvector only for vectors

- Status: Accepted (2026-12-11)
- Phase: 1  ·  Sources: `docs/PROGRESS.md` §4; `docs/plans/phase3-text-to-sql.md` §1.4 and §3.6; `README.md` (Ingestion); `src/warehouse_agent/sql/executor.py`; `docker-compose.yml`

**Rationale recorded retroactively in Phase 7.** The Phase 1 plan file is not in the repo, and no
source records which stores were compared. This ADR lists only facts that can be checked today.
The options below are the obvious alternatives, not a comparison anyone ran.

## Context

The project answers questions over 9 Olist CSV tables. The row counts in `docs/PROGRESS.md` §4
sum to 1,550,922 rows: orders 99,441; order_items 112,650; order_payments 103,886;
order_reviews 99,224; customers 99,441; sellers 3,095; products 32,951; category_translation 71;
geolocation 1,000,163. The tables are loaded once and then only read. Postgres 17 with pgvector
already has to run for the review embeddings (`docker-compose.yml`). LLM-written SQL runs against
the tables, so the store must support a locked-down, read-only connection.

## Options considered

| Option | For | Against |
|---|---|---|
| DuckDB file for tables, Postgres only for vectors | In-process; the CSV load takes about 2 s (`README.md`). A fresh read-only connection opens in about 7 ms (Phase 3 §1.4). The sandbox uses DuckDB settings: `read_only=True`, `enable_external_access=false`, locked config, `interrupt()` | Two stores to run and to keep consistent. A writer and a reader cannot hold the file at the same time |
| Postgres for tables and vectors | One store; Postgres already runs for pgvector | No recorded evaluation. The sandbox in `sql/executor.py` is written for DuckDB settings, so this path would need a new sandbox |
| Another embedded database (for example SQLite) | Not recorded | Not recorded |

## Decision

Keep the 9 tables in `data/warehouse.duckdb` and use Postgres + pgvector only for the
`documents` table that holds embeddings.

## Consequences

- Positive: SQL runs in-process on a read-only connection with external access off, no server
  round trip. Re-ingest of the tables takes about 2 s.
- Negative / accepted costs:
  - `scripts/ingest.py` holds a write lock on the DuckDB file. It cannot run while a read-only
    connection is open, and the reverse is also true (Phase 3 §3.6). Per-query connections keep the
    window to milliseconds. A conflict comes back as a structured `execution` error.
  - Two stores means two things to start and to health-check (`scripts/check_services.py`).
  - No benchmark compared DuckDB with Postgres on this data. The choice rests on the checkable
    facts above, not on measured speed.
- Measured outcome: text-to-SQL scored 19/20 on this store; see [../results.md](../results.md).
  That result says nothing about whether another store would do better.

## Revisit when

A second writer needs the tables at the same time as readers, or the data no longer fits one
local file. Also revisit if someone benchmarks Postgres for the analytics tables.
