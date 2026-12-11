"""Text-to-SQL over the DuckDB warehouse, with guardrails."""

__all__ = ["SqlResult", "SqlTool", "SqlValidationError", "ask_sql", "run_sql", "validate_sql"]

_WHERE = {
    "SqlResult": "tool",
    "SqlTool": "tool",
    "ask_sql": "tool",
    "run_sql": "tool",
    "SqlValidationError": "guard",
    "validate_sql": "guard",
}


def __getattr__(name: str):
    # Lazy, so importing one submodule does not pull in the others (and the LLM SDKs).
    if name in _WHERE:
        import importlib

        return getattr(importlib.import_module(f"warehouse_agent.sql.{_WHERE[name]}"), name)
    raise AttributeError(name)
