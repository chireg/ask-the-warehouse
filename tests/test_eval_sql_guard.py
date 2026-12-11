"""scripts/eval_sql.py refuses the paid provider without --allow-paid (no LLM, no network)."""

import importlib.util
from pathlib import Path

import pytest

from warehouse_agent.config import Settings

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "eval_sql.py"
_spec = importlib.util.spec_from_file_location("eval_sql_script", SCRIPT)
es = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(es)


def _boom(*a, **k):
    raise AssertionError("SqlTool must not be built for a refused paid run")


def test_paid_provider_refused_before_any_tool(monkeypatch, capsys):
    s = Settings(_env_file=None, llm_provider="anthropic")
    monkeypatch.setattr(es, "get_settings", lambda: s)
    monkeypatch.setattr(es.SqlTool, "from_settings", _boom)
    with pytest.raises(SystemExit) as ei:
        es.main(["--limit", "1"])
    assert ei.value.code == 2
    assert "--allow-paid" in capsys.readouterr().err


def test_allow_paid_passes_guard():
    es.paid_guard(Settings(_env_file=None, llm_provider="anthropic"), allow_paid=True)
    es.paid_guard(Settings(_env_file=None, llm_provider="gemini"), allow_paid=False)


def test_dry_run_not_guarded(monkeypatch):
    """--dry-run makes no LLM call, so it works with any provider."""
    s = Settings(_env_file=None, llm_provider="anthropic")
    monkeypatch.setattr(es, "get_settings", lambda: s)
    called = {}
    monkeypatch.setattr(es, "dry_run", lambda tool, qs, mr: called.setdefault("ok", 0))
    monkeypatch.setattr(es.SqlTool, "from_settings", lambda *a, **k: type("T", (), {"max_repairs": 1})())
    assert es.main(["--dry-run", "--limit", "1"]) == 0 and "ok" in called
