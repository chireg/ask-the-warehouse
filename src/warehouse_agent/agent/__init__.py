"""LangGraph agent that answers questions from SQL results and review/knowledge retrieval."""

__all__ = ["Agent", "AgentResult", "Turn", "ask"]

_WHERE = {
    "Agent": "agent",
    "ask": "agent",
    "AgentResult": "types",
    "Turn": "types",
}


def __getattr__(name: str):
    # Lazy, so importing the package does not pull in langgraph or the LLM SDKs.
    if name in _WHERE:
        import importlib

        return getattr(importlib.import_module(f"warehouse_agent.agent.{_WHERE[name]}"), name)
    raise AttributeError(name)
