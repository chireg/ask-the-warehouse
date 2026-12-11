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
from warehouse_agent.agent.types import AgentResult, LLMCall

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


def test_score_case_retry_fields(cases):
    calls = [
        LLMCall(node="plan", model="m", ok=True, retry_reasons=["http_503"], retry_wait_ms=500),
        LLMCall(node="answer", model="m", ok=True, retry_reasons=["http_429"], retry_wait_ms=2000),
    ]
    sc = score_case(cases["a01"], _result("x", calls=calls))
    assert sc["retry_reasons"] == ["http_503", "http_429"] and sc["retry_wait_ms"] == 2500


def test_summarize_retries_by_reason():
    base = dict(route_exact=True, passed=True, input_tokens=1, output_tokens=1,
                unknown_refs=0, uncited=False, route_ok=True, llm_calls=2, elapsed_s=1.0)  # fmt: skip
    scores = [
        dict(base, retry_reasons=["http_503", "http_429"], retry_wait_ms=2500),
        dict(base, retry_reasons=["http_503"], retry_wait_ms=500),
        dict(base),  # route-only score without retry keys
    ]
    s = summarize(scores)
    assert s["retries_by_reason"] == {"http_503": 2, "http_429": 1}
    assert s["retry_wait_s"] == 3.0


def test_reference_optional_field_accepted(cases, tmp_path):
    p = tmp_path / "ref.jsonl"
    p.write_text(json.dumps(dict(cases["a01"], reference="About 6.77%.")) + "\n")
    assert load_cases(p)[0]["reference"] == "About 6.77%."


@pytest.mark.parametrize("bad", ["", 5])
def test_reference_must_be_nonempty_string(cases, tmp_path, bad):
    p = tmp_path / "ref.jsonl"
    p.write_text(json.dumps(dict(cases["a01"], reference=bad)) + "\n")
    with pytest.raises(ValueError):
        load_cases(p)


def test_golden_has_references(cases):
    assert sum("reference" in c for c in cases.values()) >= 13
    assert not any("reference" in cases[i] for i in ("a15", "a16", "a18"))


def test_language_ignores_quoted_reviews():
    from warehouse_agent.agent.scoring import detect_language, strip_quotes

    answer = (
        'Office furniture has the lowest score at 3.49. Customers complain about weak products '
        '("Produto fraco, de péssima resistência e não recomendo para ninguém") and missing parts '
        '(“produtos incompletos, faltando peças e não veio o manual”).'
    )
    assert detect_language(strip_quotes(answer)) in ("en", "unknown")
    assert "Produto" not in strip_quotes(answer) and "faltando" not in strip_quotes(answer)
    assert detect_language('Os clientes dizem que a entrega dos pedidos "chegou tarde" e não foi boa') == "pt"


def test_sql_rules_warn_about_timestamp_day_end():
    from warehouse_agent.sql import context

    src = open(context.__file__, encoding="utf-8").read()
    assert "ts < '2018-01-01'" in src and "Never write ts <= '2017-12-31'" in src
