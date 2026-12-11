"""scripts/eval_agent.py with fakes only: no network, no Postgres, no models."""

import importlib.util
import io
import json
from pathlib import Path

import pytest
from agent_fakes import FakeSql, plan_json, sql_ok

from langfuse_fakes import FakeLangfuse, fake_propagate

from warehouse_agent.agent.agent import Agent
from warehouse_agent.agent.langfuse_tracer import LangfuseTracer
from warehouse_agent.config import Settings
from warehouse_agent.llm import FakeLLM

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "eval_agent.py"
_spec = importlib.util.spec_from_file_location("eval_agent_script", SCRIPT)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def case(cid, question, routes, statuses, cite_kinds=()):
    return {
        "id": cid, "question": question, "history": [], "routes": routes, "statuses": statuses,
        "lang": "en", "cite_kinds": list(cite_kinds), "cite_contains": [], "numbers": [],
        "keywords": [], "forbid": [],
    }  # fmt: skip


OFF = case("t1", "weather?", ["none"], ["off_topic"])
SQL = case("t2", "How many orders?", ["sql"], ["answered"], ["sql"])
OFF_PLAN = plan_json("none", none_reason="off_topic", reply="Only Olist questions.")
SQL_RESPONSES = [
    plan_json("sql", sql_question="How many orders?"),
    {"sql": "SELECT 3"},
    {"answer": "There are 3 orders [S1].", "insufficient": False},
]


def mk_agent(responses, **kw):
    fake = FakeLLM(responses)
    sql = FakeSql(sql_ok(["n"], [[3]]))
    return fake, Agent(fake, sql, None, **kw)


def test_full_mode_two_cases():
    fake, agent = mk_agent([OFF_PLAN, *SQL_RESPONSES])
    out = []
    r = ev.run_eval(agent, [OFF, SQL], out=out.append)
    assert len(r["scores"]) == 2 and not r["stopped_early"]
    assert r["summary"]["route_accuracy"] == 1.0
    assert r["calls_used"] == sum(s["llm_calls"] for s in r["scores"]) == 4  # 1 + 3
    assert any(line.startswith("t1 PASS") for line in out)


def test_max_calls_stops_before_second_case():
    fake, agent = mk_agent([OFF_PLAN])
    r = ev.run_eval(agent, [OFF, SQL], max_calls=4, out=lambda *_: None)
    assert agent.config.max_llm_calls == 4
    assert len(r["scores"]) == 1 and r["stopped_early"] and r["calls_used"] == 1
    assert len(fake.calls) == 1


def test_failure_log_includes_evidence_answer_and_expected_number():
    _, agent = mk_agent(SQL_RESPONSES)
    log = io.StringIO()
    ev.run_eval(agent, [SQL | {"numbers": [9]}], log=log)
    record = json.loads(log.getvalue())
    assert record["case"]["numbers"] == [9]
    assert not record["score"]["numbers_ok"]
    assert record["result"]["sql"]["rows"] == [[3]]
    assert "[S1]" in record["result"]["evidence"][0]["text"]
    assert record["result"]["answer"] == "There are 3 orders [S1]."


def test_route_only_one_call_each():
    fake, agent = mk_agent([OFF_PLAN, plan_json("sql", sql_question="q")])
    r = ev.run_eval(agent, [OFF, SQL], route_only=True, out=lambda *_: None)
    assert len(fake.calls) == 2 and r["calls_used"] == 2
    assert all("route_ok" in s and s["route_ok"] for s in r["scores"])
    assert r["summary"]["route_accuracy"] == 1.0


def test_rate_limit_stops_early():
    from warehouse_agent.llm import LLMError

    fake, agent = mk_agent([LLMError("rate_limit", "quota")])
    r = ev.run_eval(agent, [OFF, SQL], out=lambda *_: None)
    assert r["stopped_early"] and len(r["scores"]) == 1


def test_delay_sleeps_between_questions():
    _, agent = mk_agent([OFF_PLAN, OFF_PLAN])
    slept = []
    ev.run_eval(agent, [OFF, OFF | {"id": "t3"}], delay=2.5, out=lambda *_: None, sleep=slept.append)
    assert slept == [2.5]


def test_paid_guard_exits_2_before_building_agent(monkeypatch):
    monkeypatch.setattr(ev, "get_settings", lambda: Settings(_env_file=None, llm_provider="anthropic"))

    def boom(*a, **k):
        raise AssertionError("agent built")

    monkeypatch.setattr(ev.Agent, "from_settings", boom)
    with pytest.raises(SystemExit) as e:
        ev.main(["--ids", "a01"])
    assert e.value.code == 2


def test_dry_run_no_agent(monkeypatch, capsys):
    monkeypatch.setattr(ev, "get_settings", lambda: Settings(_env_file=None))

    def boom(*a, **k):
        raise AssertionError("agent built")

    monkeypatch.setattr(ev.Agent, "from_settings", boom)
    assert ev.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "20 questions" in out and "LLM calls made: 0" in out


def test_warmup_in_summary_and_retry_rows():
    fake, agent = mk_agent([OFF_PLAN])
    r = ev.run_eval(agent, [OFF], out=lambda *_: None, warmup_s=9.3)
    assert r["warmup_s"] == 9.3
    r["summary"]["retries_by_reason"] = {"http_503": 2}
    r["summary"]["retry_wait_s"] = 1.5
    out = []
    ev.print_summary(r, 1, False, out=out.append)
    text = "\n".join(out)
    assert "Warm-up (excluded from latency) | 9.3 s" in text
    assert "http_503: 2" in text and "Retry wait total | 1.5 s" in text


def test_warmup_flag_runs_agent_warmup(monkeypatch, capsys):
    fake, agent = mk_agent([OFF_PLAN])
    monkeypatch.setattr(ev, "get_settings", lambda: Settings(_env_file=None, agent_warmup=False))
    monkeypatch.setattr(ev.Agent, "from_settings", lambda s, **kw: agent)
    monkeypatch.setattr(ev, "load_cases", lambda p: [OFF])
    assert ev.main(["--warmup", "--delay", "0", "--no-log"]) == 0
    out = capsys.readouterr().out
    assert "Warm-up:" in out and "retrieval unavailable" in out


def test_warmup_skipped_in_route_only(monkeypatch, capsys):
    fake, agent = mk_agent([OFF_PLAN])
    monkeypatch.setattr(ev, "get_settings", lambda: Settings(_env_file=None, agent_warmup=True))
    monkeypatch.setattr(ev.Agent, "from_settings", lambda s, **kw: agent)
    monkeypatch.setattr(ev, "load_cases", lambda p: [OFF])
    assert ev.main(["--route-only", "--delay", "0", "--no-log"]) == 0
    out = capsys.readouterr().out
    assert "warm-up skipped (planner only)" in out and "Warm-up:" not in out


def _tracer(fake=None):
    fake = fake or FakeLangfuse()
    return LangfuseTracer(fake, propagate=fake_propagate, tags=("agent", "eval"))


def _spy_kw(agent, name):
    """Record the keyword arguments each call of agent.<name> receives."""
    orig = getattr(agent, name)
    seen = []

    def spy(*args, **kw):
        seen.append(kw)
        return orig(*args, **kw)

    setattr(agent, name, spy)
    return seen


def test_run_eval_binds_case_tags():
    _, agent = mk_agent([OFF_PLAN, OFF_PLAN])
    seen = _spy_kw(agent, "ask")
    tracer = _tracer()
    fake = tracer.client
    cases = [OFF | {"id": "a15"}, OFF | {"id": "a16"}]
    ev.run_eval(agent, cases, out=lambda *_: None, tracer=tracer, run_name="run-x")
    assert len(seen) == 2
    bound = [kw["tracer"] for kw in seen]
    assert all(isinstance(t, LangfuseTracer) for t in bound)
    assert [t.session_id for t in bound] == ["run-x", "run-x"]
    assert "case:a15" in bound[0].tags and "run:run-x" in bound[0].tags and "eval" in bound[0].tags
    assert "case:a16" in bound[1].tags and "case:a15" not in bound[1].tags
    roots = [r for r in fake.roots]
    assert [r.name for r in roots] == ["eval/a15", "eval/a16"]
    assert roots[0].propagated["session_id"] == "run-x"
    assert "case:a15" in roots[0].propagated["tags"]


def test_scores_pushed_with_run_id():
    _, agent = mk_agent([OFF_PLAN])
    tracer = _tracer()
    fake = tracer.client
    log = io.StringIO()
    ev.run_eval(agent, [OFF], out=lambda *_: None, log=log, tracer=tracer, run_name="r1",
                score_sink=tracer)
    record = json.loads(log.getvalue())
    trace_id = fake.roots[0].kw["trace_context"]["trace_id"]
    assert record["trace_id"] == trace_id == record["result"]["run_id"]
    assert record["run_name"] == "r1"
    passed = [s for s in fake.scores if s["name"] == "eval_passed"]
    assert len(passed) == 1
    assert passed[0]["trace_id"] == trace_id
    assert passed[0]["data_type"] == "BOOLEAN" and passed[0]["value"] == 1.0
    assert passed[0]["comment"] is None
    names = {s["name"] for s in fake.scores}
    assert {"eval_llm_calls", "eval_retry_wait_s", "route_ok", "status_ok"} <= names
    assert all(s["trace_id"] == trace_id for s in fake.scores)


def test_failed_case_scores_carry_first_failed_check():
    _, agent = mk_agent(SQL_RESPONSES)
    tracer = _tracer()
    fake = tracer.client
    ev.run_eval(agent, [SQL | {"numbers": [9]}], out=lambda *_: None, tracer=tracer,
                score_sink=tracer)
    failed = next(s for s in fake.scores if s["name"] == "eval_passed")
    assert failed["value"] == 0.0 and failed["comment"] == "numbers_ok"
    numbers = next(s for s in fake.scores if s["name"] == "numbers_ok")
    assert numbers["data_type"] == "BOOLEAN" and numbers["value"] == 0.0


def test_route_only_traced_and_scored():
    _, agent = mk_agent([OFF_PLAN, plan_json("sql", sql_question="q")])
    seen = _spy_kw(agent, "plan_only")
    tracer = _tracer()
    fake = tracer.client
    log = io.StringIO()
    r = ev.run_eval(agent, [OFF, SQL], route_only=True, out=lambda *_: None, log=log,
                    tracer=tracer, run_name="ro", score_sink=tracer)
    assert len(seen) == 2 and all(isinstance(kw["tracer"], ev._RunIdTracer) for kw in seen)
    records = [json.loads(line) for line in log.getvalue().splitlines()]
    trace_ids = [rec["trace_id"] for rec in records]
    assert all(trace_ids) and len(set(trace_ids)) == 2
    assert [root.kw["trace_context"]["trace_id"] for root in fake.roots] == trace_ids
    route_scores = [s for s in fake.scores if s["name"] == "route_ok"]
    assert [s["trace_id"] for s in route_scores] == trace_ids
    assert all(s["value"] == 1.0 and s["data_type"] == "BOOLEAN" for s in route_scores)
    assert r["traces"] == 2 and r["scores_pushed"] == len(fake.scores)



def test_no_scores_flag(monkeypatch, tmp_path, capsys):
    _, agent = mk_agent([OFF_PLAN])
    tracer = _tracer()
    fake = tracer.client
    monkeypatch.setattr(ev, "get_settings", lambda: Settings(_env_file=None, agent_warmup=False,
                                                             eval_runs_dir=tmp_path))
    monkeypatch.setattr(ev, "build_tracer", lambda s, **kw: tracer)
    monkeypatch.setattr(ev.Agent, "from_settings", lambda s, **kw: agent)
    monkeypatch.setattr(ev, "load_cases", lambda p: [OFF])
    assert ev.main(["--tracing", "langfuse", "--no-scores", "--no-log", "--delay", "0"]) == 0
    assert fake.roots and fake.scores == []
    assert fake.flushes == 1
    assert "Langfuse: 1 traces, 0 scores" in capsys.readouterr().out


def test_tracing_none_builds_no_tracer(monkeypatch, capsys):
    _, agent = mk_agent([OFF_PLAN])

    def boom(*a, **k):
        raise AssertionError("tracer built")

    seen = {}

    def from_settings(s, **kw):
        seen.update(kw)
        return agent

    monkeypatch.setattr(ev, "get_settings", lambda: Settings(_env_file=None, agent_warmup=False))
    monkeypatch.setattr(ev, "build_tracer", boom)
    monkeypatch.setattr(ev.Agent, "from_settings", from_settings)
    monkeypatch.setattr(ev, "load_cases", lambda p: [OFF])
    assert ev.main(["--tracing", "none", "--no-log", "--delay", "0"]) == 0
    assert seen == {"tracer": None}
    assert "Langfuse: tracing off" in capsys.readouterr().out


def test_default_log_path(monkeypatch, tmp_path, capsys):
    _, agent = mk_agent([OFF_PLAN])
    fake = FakeLangfuse()
    tracer = _tracer(fake)
    runs = tmp_path / "runs"
    monkeypatch.setattr(ev, "get_settings", lambda: Settings(_env_file=None, agent_warmup=False,
                                                             eval_runs_dir=runs))
    monkeypatch.setattr(ev, "build_tracer", lambda s, **kw: tracer)
    monkeypatch.setattr(ev.Agent, "from_settings", lambda s, **kw: agent)
    monkeypatch.setattr(ev, "load_cases", lambda p: [OFF])
    assert ev.main(["--tracing", "langfuse", "--run-name", "rn-test", "--delay", "0"]) == 0
    log_file = runs / "rn-test.jsonl"
    assert log_file.exists()
    record = json.loads(log_file.read_text(encoding="utf-8").splitlines()[0])
    assert record["run_name"] == "rn-test"
    assert record["trace_id"] == fake.roots[0].kw["trace_context"]["trace_id"]
    assert f"Log: {log_file}" in capsys.readouterr().out


def test_dry_run_unchanged(monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("tracer or agent built")

    monkeypatch.setattr(ev, "get_settings", lambda: Settings(_env_file=None, tracing="langfuse"))
    monkeypatch.setattr(ev, "build_tracer", boom)
    monkeypatch.setattr(ev.Agent, "from_settings", boom)
    assert ev.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "LLM calls made: 0" in out
