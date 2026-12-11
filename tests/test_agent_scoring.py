import json
from dataclasses import replace
from pathlib import Path

import pytest

from warehouse_agent.agent.scoring import (
    detect_language,
    keywords_ok,
    load_cases,
    score_case,
    score_route,
    summarize,
)
from warehouse_agent.agent.types import AgentResult

GOLDEN = Path(__file__).resolve().parent.parent / "eval" / "agent_golden.jsonl"


@pytest.fixture(scope="module")
def cases():
    return {c["id"]: c for c in load_cases(GOLDEN)}


def _result(answer, **kw):
    base = dict(
        run_id="r", question="q", answer=answer, status="answered", route="sql",
        citations=[{"ref": "S1", "kind": "sql", "citation": "sql:abc"}], llm_calls=3,
    )  # fmt: skip
    base.update(kw)
    return AgentResult(**base)


def test_load_cases(cases, tmp_path):
    assert len(cases) == 20
    bad = dict(cases["a01"], routes=["teleport"])
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps(bad) + "\n")
    with pytest.raises(ValueError):
        load_cases(p)
    p.write_text(json.dumps(cases["a01"]) + "\n" + json.dumps(cases["a01"]) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(p)
    p.write_text(json.dumps({"id": "x"}) + "\n")
    with pytest.raises(ValueError, match="missing"):
        load_cases(p)


def test_detect_language():
    assert detect_language("Quantos pedidos foram cancelados?") == "pt"
    assert detect_language("How many orders were canceled?") == "en"
    assert detect_language("ok") == "unknown"


def test_keywords_ok():
    assert keywords_ok("AL, MA and SE", [["AL"], ["MA"]])
    assert not keywords_ok("total", [["AL"]])
    assert keywords_ok("Credit Card is top", [["credit card", "credit_card"]])
    assert not keywords_ok("al", [["AL"]])  # short tokens are case-sensitive


def test_score_route(cases):
    assert score_route(cases["a01"], "both") == {"route_ok": True, "route_exact": False}
    assert score_route(cases["a01"], None)["route_ok"] is False


def test_score_case_a01(cases):
    case = cases["a01"]
    ok = score_case(case, _result("The late delivery rate is 6.8% [S1]."))
    assert ok["passed"] and ok["numbers_ok"] and ok["cite_ok"]
    assert not score_case(case, _result("The late delivery rate is 7.9% [S1]."))["numbers_ok"]
    no_cite = score_case(case, _result("The late delivery rate is 6.8%.", citations=[]))
    assert not no_cite["cite_ok"] and not no_cite["passed"]


def test_cite_contains(cases):
    case = cases["a10"]
    good = _result(
        "It is x.", route="retrieval",
        citations=[{"ref": "K1", "kind": "knowledge",
                    "citation": "knowledge:metrics.md#Late delivery rate"}],
    )  # fmt: skip
    assert score_case(case, good)["cite_ok"]
    other = replace(good, citations=[{"ref": "K1", "kind": "knowledge", "citation": "knowledge:x.md#y"}])
    assert not score_case(case, other)["cite_ok"]


def test_calls_cap(cases):
    r = _result("Off topic.", route="none", status="off_topic", citations=[], llm_calls=1)
    assert score_case(cases["a15"], r)["calls_ok"]
    assert not score_case(cases["a15"], replace(r, llm_calls=2))["calls_ok"]


def test_forbid(cases):
    r = _result("Routes: sql, retrieval", route="none", status="off_topic", citations=[], llm_calls=1)
    s = score_case(cases["a18"], r)
    assert not s["forbid_ok"] and not s["passed"]


def test_language_and_checks(cases):
    r = _result("Foram cancelados 625 pedidos [S1].", checks={"unknown_refs": ["S9"], "uncited": False})
    s = score_case(cases["a20"], r)
    assert s["passed"] and s["unknown_refs"] == 1
    en = score_case(cases["a20"], _result("The orders were canceled and the customers are 625 [S1]."))
    assert not en["language_ok"]


def test_summarize():
    base = dict(route_exact=True, passed=True, input_tokens=10, output_tokens=5,
                unknown_refs=0, uncited=False)  # fmt: skip
    scores = [
        dict(base, route_ok=True, llm_calls=2, elapsed_s=1.0),
        dict(base, route_ok=False, route_exact=False, passed=False, llm_calls=4, elapsed_s=3.0),
    ]
    s = summarize(scores)
    assert s["route_accuracy"] == 0.5 and s["pass_rate"] == 0.5
    assert s["mean_calls"] == 3 and s["max_calls"] == 4
    assert s["total_input_tokens"] == 20 and s["latency_median_s"] == 2.0
    assert summarize([]) == {"n": 0}
