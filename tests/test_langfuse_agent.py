"""End to end: Agent + LangfuseTracer with fakes. No server, no network."""

from agent_fakes import FakeRetriever, FakeSql, plan_json, sql_ok
from langfuse_fakes import FakeLangfuse, fake_propagate

from warehouse_agent.agent.agent import Agent
from warehouse_agent.agent.langfuse_tracer import LangfuseTracer
from warehouse_agent.llm import FakeLLM, LLMResponse


class TokenLLM(FakeLLM):
    def complete(self, *a, **k):
        r = super().complete(*a, **k)
        return LLMResponse(r.text, r.data, r.model, input_tokens=10, output_tokens=5)


def _agent(tracer=None):
    llm = TokenLLM([
        plan_json("sql", sql_question="how many"),
        {"sql": "SELECT 1"},
        {"answer": "There are 42 [1].", "insufficient": False},
    ])
    sql = FakeSql(sql_ok(["n"], [[42]], sql="SELECT 42 AS n"))
    return Agent(llm, sql, FakeRetriever(), tracer=tracer)


def _all_tags(root):
    tags = set()
    for o in [root, *root.owner.all]:
        t = o.propagated.get("tags") or []
        tags.update(t)
        for u in o.updates:
            tags.update(u.get("tags") or [])
    return tags


def test_end_to_end_trace_shape():
    fl = FakeLangfuse()
    r = _agent(LangfuseTracer(fl, propagate=fake_propagate)).ask("q")
    assert r.status == "answered"
    assert len(fl.roots) == 1
    root = fl.roots[0]
    assert root.kw["trace_context"]["trace_id"] == r.run_id
    nodes = [o for o in root.children if o.name in {"plan", "sql", "retrieve", "answer", "check", "finish"}]
    assert len(nodes) == 5
    gens = [o for o in fl.all if o.as_type == "generation"]
    assert sorted(g.name for g in gens) == ["answer.llm", "plan.llm", "sql.llm"]
    sql_node = next(o for o in nodes if o.name == "sql")
    assert sql_node.merged()["output"]["detail"]["sql"]
    assert "route:sql" in _all_tags(root)
    assert all(o.ended for o in fl.all)


def test_answer_same_with_noop_tracer():
    traced = _agent(LangfuseTracer(FakeLangfuse(), propagate=fake_propagate)).ask("q")
    plain = _agent().ask("q")
    assert traced.answer == plain.answer and traced.status == plain.status


class _Boom:
    def __getattr__(self, name):
        def f(*a, **k):
            raise RuntimeError("langfuse down")

        return f


def test_langfuse_failure_does_not_change_answer():
    r = _agent(LangfuseTracer(_Boom(), propagate=fake_propagate)).ask("q")
    assert r.status == "answered"
