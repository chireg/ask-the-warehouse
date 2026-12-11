"""Smoke test for Phase 0: is the local infrastructure up and configured?

    uv run python scripts/check_services.py

Checks: raw CSVs present, DuckDB warehouse readable through the SQL guard and read-only
sandbox (no LLM call), Postgres reachable with pgvector installed, Langfuse healthy
and accepting our API keys, and the LLM provider chosen by LLM_PROVIDER (Gemini API key, or
Anthropic WIF / API key) accepted by its API. Exits non-zero if any check fails.
"""

import sys

import httpx
import psycopg

from warehouse_agent.config import get_settings


def check(name: str, fn) -> bool:
    try:
        detail = fn()
        print(f"[ OK ] {name}: {detail}")
        return True
    except Exception as exc:  # report every failure, keep checking the rest
        print(f"[FAIL] {name}: {exc}")
        return False


def raw_csvs() -> str:
    files = list(get_settings().raw_data_dir.glob("*.csv"))
    if len(files) < 9:
        raise RuntimeError(f"expected 9 CSVs, found {len(files)}; run scripts/download_data.py")
    return f"{len(files)} files"


def warehouse_sql() -> str:
    from warehouse_agent.sql.executor import execute_readonly
    from warehouse_agent.sql.guard import validate_sql

    s = get_settings()
    g = validate_sql("SELECT count(*) AS n FROM orders", s.sql_max_rows)
    r = execute_readonly(
        s.resolve(s.duckdb_path),
        g.sql,
        max_rows=1,
        timeout_seconds=s.sql_timeout_seconds,
        memory_limit=s.sql_memory_limit,
    )
    if r.error:
        raise RuntimeError(r.error)
    blocked = execute_readonly(
        s.resolve(s.duckdb_path), "SELECT * FROM read_csv('README.md')", max_rows=1, timeout_seconds=5
    )
    if blocked.error is None:
        raise RuntimeError("sandbox did not block a file read")
    return f"{r.rows[0][0]} orders, read-only sandbox blocks file access"


def pgvector() -> str:
    with psycopg.connect(get_settings().pg_dsn, connect_timeout=3) as conn:
        row = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
    if row is None:
        raise RuntimeError("connected, but the vector extension is not installed")
    return f"pgvector {row[0]}"


def langfuse() -> str:
    s = get_settings()
    health = httpx.get(f"{s.langfuse_host}/api/public/health", timeout=5)
    health.raise_for_status()
    if not (s.langfuse_public_key and s.langfuse_secret_key):
        raise RuntimeError("server up, but LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY not set")
    auth = (s.langfuse_public_key, s.langfuse_secret_key.get_secret_value())
    projects = httpx.get(f"{s.langfuse_host}/api/public/projects", auth=auth, timeout=5)
    projects.raise_for_status()
    return f"healthy, keys accepted ({health.json().get('version', '?')})"


def tracing_status() -> str:
    s = get_settings()
    if s.tracing == "none":
        return "off (TRACING=none)"
    from warehouse_agent.agent.langfuse_tracer import build_tracer

    tracer = build_tracer(s)
    if tracer is None:
        raise RuntimeError("tracing unavailable: keys missing, Langfuse unreachable or SDK setup failed (see log)")
    try:
        return f"langfuse \u2192 {s.langfuse_host}, env {s.langfuse_environment}"
    finally:
        tracer.close()


def anthropic_auth() -> str:
    s = get_settings()
    mode = s.anthropic_auth_mode()
    if mode is None:
        raise RuntimeError(
            "no credential: set ANTHROPIC_FEDERATION_RULE_ID, ANTHROPIC_ORGANIZATION_ID and "
            "ANTHROPIC_IDENTITY_TOKEN_FILE (or ANTHROPIC_IDENTITY_TOKEN) in .env"
        )
    if mode == "federation" and s.anthropic_identity_token_file:
        token_file = s.resolve(s.anthropic_identity_token_file)
        if not token_file.is_file():
            raise RuntimeError(f"identity token file not found: {token_file}")
    # One tiny authenticated call proves the credential works end to end.
    # models.retrieve costs no tokens.
    import anthropic

    s.export_anthropic_env()
    model = anthropic.Anthropic().models.retrieve(s.anthropic_model)
    return f"{mode} auth works, model {model.id} available"


def gemini_auth() -> str:
    s = get_settings()
    if not (s.gemini_api_key and s.gemini_api_key.get_secret_value()):
        raise RuntimeError("GEMINI_API_KEY not set: create one at https://aistudio.google.com/apikey")
    # Looking up the model costs nothing and proves the key works and the model id exists.
    from google import genai

    client = genai.Client(api_key=s.gemini_api_key.get_secret_value())
    model = client.models.get(model=s.gemini_model)
    return f"API key works, model {model.name} available"


def agent_graph() -> str:
    from warehouse_agent.agent.agent import Agent
    from warehouse_agent.llm import FakeLLM

    # FakeLLM([]) raises if called, so this check can never reach a provider.
    agent = Agent.from_settings(llm=FakeLLM([]))
    try:
        detail = f"graph ok, {len(agent.categories)} categories, {len(agent.knowledge_sections)} doc sections"
        if agent.warnings:
            detail += "; retrieval unavailable" if any("retrieval" in w for w in agent.warnings) else f"; {agent.warnings[0]}"
        return detail
    finally:
        agent.close()


def main() -> int:
    s = get_settings()
    llm_check = {
        "gemini": ("Gemini auth", gemini_auth),
        "anthropic": ("Anthropic auth", anthropic_auth),
    }[s.llm_provider]
    results = [
        check("Raw CSVs", raw_csvs),
        check("DuckDB warehouse (guarded)", warehouse_sql),
        check("Postgres + pgvector", pgvector),
        check("Langfuse", langfuse),
        check("Tracing", tracing_status),
        check("Agent graph (no LLM)", agent_graph),
        check(f"{llm_check[0]} (LLM_PROVIDER={s.llm_provider})", llm_check[1]),
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
