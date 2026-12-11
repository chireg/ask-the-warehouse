"""Smoke test for Phase 0: is the local infrastructure up and configured?

    uv run python scripts/check_services.py

Checks: raw CSVs present, Postgres reachable with pgvector installed, Langfuse healthy
and accepting our API keys, Anthropic key present. Exits non-zero if any check fails.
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


def anthropic_key() -> str:
    key = get_settings().anthropic_api_key
    if key is None or not key.get_secret_value():
        raise RuntimeError("ANTHROPIC_API_KEY is empty in .env")
    return "set"


def main() -> int:
    results = [
        check("Raw CSVs", raw_csvs),
        check("Postgres + pgvector", pgvector),
        check("Langfuse", langfuse),
        check("Anthropic API key", anthropic_key),
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
