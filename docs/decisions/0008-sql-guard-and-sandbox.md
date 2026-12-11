# 0008. SQL safety in two layers: a sqlglot guard and a read-only sandbox, running the regenerated SQL

- Status: Accepted (2026-12-11)
- Phase: 3  ·  Sources: [Phase 3 plan §1.3, §1.4, §3.2, §3.4, §3.5, §3.3](../plans/phase3-text-to-sql.md), [README Text-to-SQL guardrails](../../README.md), `src/warehouse_agent/sql/guard.py`, `src/warehouse_agent/sql/executor.py`, [PROGRESS §5 and §3a](../PROGRESS.md)

## Context

An LLM writes SQL that runs on the warehouse. The question text is untrusted, and the plan's threat
model says the guard and sandbox must not depend on the LLM's cooperation. The worst injected outcome
should be a wrong or slow read-only query, capped by timeout, memory and rows (Phase 3 §3.2). DuckDB
can read files, list settings and run `PRAGMA`, so a prompt alone is not enough.

## Options considered

| Option | For | Against |
|---|---|---|
| Static guard only (sqlglot) | Blocks bad statements before they reach DuckDB | Parser gaps and dialect differences can let something through. Does not limit memory or time |
| Sandbox only (read-only connection, external access off) | Enforced by the database itself | `PRAGMA`, `current_setting` and `duckdb_settings()` still run under the DuckDB settings, so only the parser blocks them (Phase 3 §3.5) |
| Both layers | Each covers what the other cannot | More code and more rejected queries |
| Add an LLM self-check of the SQL meaning | Might catch wrong SQL | Doubles the cost. Not chosen (Phase 3 §3.3) |

Sub-choice: run the user's original SQL string after validating it, or run the regenerated AST. The
plan picks the AST so that what runs is exactly what was validated, with no parser differential
between sqlglot and DuckDB.

## Decision

Use both layers. The guard (`sql/guard.py`) parses with sqlglot and allows one statement that is a
`SELECT`, `WITH` or set operation. It rejects DDL, DML, `PRAGMA`, `ATTACH`, `COPY`, `INSTALL`, `LOAD`
and similar, limits `FROM` and `JOIN` to the 9 warehouse tables or CTEs, denies file, network and
metadata functions, and forces a `LIMIT` of `SQL_MAX_ROWS` or less. The executor (`sql/executor.py`)
runs the regenerated SQL on a fresh read-only connection with `enable_external_access=false`, no
extension auto-install or auto-load, no Python replacement scans, a memory limit
(`SQL_MEMORY_LIMIT`) and locked configuration. A timer calls `interrupt()` after
`SQL_TIMEOUT_SECONDS`. Every failure returns a structured result, never an exception.

## Consequences

- Positive: injected or mistaken SQL cannot write, read files or reach the network. Guard errors are written so the LLM can repair from them (at most `SQL_MAX_REPAIRS`=1 repair).
- Negative / accepted costs:
  - Valid but wrong SQL is the main residual risk and is not solved (Phase 3 §3.3). The `notes` field states the definition used and the SQL is shown so users can check it.
  - DuckDB-only syntax such as `GROUP BY ALL` may fail to parse. That counts as a validation error and costs a repair call (Phase 3 §3.4).
  - Regenerating SQL could change its meaning. The golden round-trip test covers only the golden queries.
  - `temp_directory` spill next to the DB file is still allowed (Phase 3 §3.5).
- Measured outcome: examples of valid but wrong SQL. In the SQL eval, q15 excluded canceled and unavailable orders, which the reference does not (a defensible reading, 19 of 20 passed). In the agent eval, a04 filtered a timestamp with `<= '2017-12-31'` and lost orders from 31 December. The SQL rules now require half-open date ranges and a live re-run passed. See [results.md](../results.md).

## Revisit when

Wrong-but-valid SQL shows up often in real use, which would justify a semantic check. Or when DuckDB
syntax rejections cost too many repair calls, which would justify widening the guard.
