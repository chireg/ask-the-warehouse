"""Agent construction, plan_only and close. Fakes only."""

from agent_fakes import FakeRetriever, FakeSql, plan_json, sql_ok

from warehouse_agent.agent.agent import Agent
from warehouse_agent.agent.graph import build_graph
from warehouse_agent.agent.types import LLMCall, Plan
from warehouse_agent.config import Settings
from warehouse_agent.llm import FakeLLM


def test_from_settings_without_retriever(warehouse, monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("pg down")

    monkeypatch.setattr("warehouse_agent.retrieval.Retriever.from_settings", boom)
    s = Settings(_env_file=None, duckdb_path=warehouse, sql_knowledge="pinned")
    agent = Agent.from_settings(s, llm=FakeLLM([]))
    assert agent.retriever is None
    assert any("retrieval unavailable" in w for w in agent.warnings)
    assert agent.categories == ["health_beauty"]
    assert agent.knowledge_sections and all("#" in x for x in agent.knowledge_sections)
    agent.close()


def test_plan_only_one_call():
    fake = FakeLLM([plan_json("sql", sql_question="q")])
    plan, calls, warnings = Agent(fake, None, None).plan_only("q")
    assert isinstance(plan, Plan) and plan.route == "sql"
    assert len(fake.calls) == 1 and len(calls) == 1 and isinstance(calls[0], LLMCall)
    assert warnings == []


def test_plan_only_error_returns_no_plan():
    from warehouse_agent.llm import LLMError

    plan, calls, warnings = Agent(FakeLLM([LLMError("api", "x")]), None, None).plan_only("q")
    assert plan is None and len(calls) == 1 and warnings


def test_close_closes_owned():
    rt, sql = FakeRetriever(), FakeSql(sql_ok(["a"], [[1]]))
    Agent(FakeLLM([]), sql, rt, owned=[rt, sql]).close()
    assert rt.closed and sql.closed


def test_graph_mermaid():
    m = build_graph().get_graph().draw_mermaid()
    for n in ("plan", "sql", "retrieve", "answer", "check", "finish"):
        assert n in m


def test_agent_ask_never_raises_on_bad_llm():
    class Bad:
        name = "bad"

        def complete(self, *a, **k):
            raise ValueError("kaboom")

    r = Agent(Bad(), None, None).ask("hi")
    assert r.status == "error" and r.llm_calls == 1
