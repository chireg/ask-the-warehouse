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


def test_plan_only_traces_run():
    from warehouse_agent.agent.trace import RecordingTracer

    tr = RecordingTracer()
    fake = FakeLLM([plan_json("sql", sql_question="q")])
    plan, _, _ = Agent(fake, None, None).plan_only("q", tracer=tr)
    assert [k for k, _ in tr.events] == ["start_run", "llm_start", "llm_call", "end_run"]
    assert tr.events[0][1]["metadata"]["mode"] == "plan_only"
    res = tr.events[-1][1]["result"]
    assert res["route"] == "sql" and res["status"] == "planned" and res["llm_calls"] == 1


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


def test_warmup_searches_once_without_llm():
    rt, fake = FakeRetriever(), FakeLLM([])
    w = Agent(fake, None, rt).warmup()
    assert w["ok"] and w["error"] is None and w["llm_calls"] == 0 and w["ms"] >= 0
    assert len(rt.calls) == 1 and rt.calls[0][0] == "entrega atrasada" and rt.calls[0][1] == 1
    assert rt.calls[0][2].source == "review" and rt.calls[0][3] is True
    assert fake.calls == []


def test_warmup_without_retriever():
    w = Agent(FakeLLM([]), None, None).warmup()
    assert not w["ok"] and w["error"] == "retrieval unavailable" and w["llm_calls"] == 0


def test_warmup_never_raises():
    w = Agent(FakeLLM([]), None, FakeRetriever(raises=RuntimeError("db down"))).warmup()
    assert not w["ok"] and w["error"] == "RuntimeError: db down"


class _FakeTracer:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


def _no_retriever(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("pg down")

    monkeypatch.setattr("warehouse_agent.retrieval.Retriever.from_settings", boom)


def test_from_settings_builds_tracer_when_enabled(warehouse, monkeypatch):
    _no_retriever(monkeypatch)
    seen = {}
    fake = _FakeTracer()

    def fake_build(s, *, tags=(), **kw):
        seen["tags"] = tags
        return fake

    monkeypatch.setattr("warehouse_agent.agent.langfuse_tracer.build_tracer", fake_build)
    s = Settings(_env_file=None, duckdb_path=warehouse, sql_knowledge="pinned", tracing="langfuse")
    agent = Agent.from_settings(s, llm=FakeLLM([]), trace_tags=("cli",))
    assert seen["tags"] == ("cli",)
    assert not any("tracing unavailable" in w for w in agent.warnings)
    agent.close()
    assert fake.closed == 1
    assert agent.owned[-1] is fake  # closed last


def test_from_settings_tracer_none_warns(warehouse, monkeypatch):
    _no_retriever(monkeypatch)
    monkeypatch.setattr("warehouse_agent.agent.langfuse_tracer.build_tracer", lambda s, **k: None)
    s = Settings(_env_file=None, duckdb_path=warehouse, sql_knowledge="pinned", tracing="langfuse")
    agent = Agent.from_settings(s, llm=FakeLLM([]))
    assert any("tracing unavailable" in w for w in agent.warnings)
    agent.close()


def test_from_settings_tracer_failure_warns(warehouse, monkeypatch):
    _no_retriever(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("sdk exploded")

    monkeypatch.setattr("warehouse_agent.agent.langfuse_tracer.build_tracer", boom)
    s = Settings(_env_file=None, duckdb_path=warehouse, sql_knowledge="pinned", tracing="langfuse")
    agent = Agent.from_settings(s, llm=FakeLLM([]))
    assert any("tracing unavailable" in w for w in agent.warnings)
    agent.close()


def test_from_settings_tracing_none_no_import(warehouse, monkeypatch):
    _no_retriever(monkeypatch)

    def boom(*a, **k):
        raise AssertionError("build_tracer must not run")

    monkeypatch.setattr("warehouse_agent.agent.langfuse_tracer.build_tracer", boom)
    s = Settings(_env_file=None, duckdb_path=warehouse, sql_knowledge="pinned", tracing="none")
    agent = Agent.from_settings(s, llm=FakeLLM([]))
    assert not any("tracing" in w for w in agent.warnings)
    agent.close()
