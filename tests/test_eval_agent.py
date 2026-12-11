"""scripts/eval_agent.py with fakes only: no network, no Postgres, no models."""

import importlib.util
import io
import json
from pathlib import Path

import pytest
from agent_fakes import FakeSql, plan_json, sql_ok

from warehouse_agent.agent.agent import Agent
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
