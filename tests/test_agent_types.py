import json
import subprocess
import sys

from warehouse_agent.agent.types import (
    AgentConfig,
    AgentResult,
    Evidence,
    LLMCall,
    Plan,
    RetrievalPlan,
)
from warehouse_agent.config import Settings


def test_plan_needs():
    p = Plan(route="both")
    assert p.needs_sql and p.needs_retrieval
    n = Plan(route="none")
    assert not n.needs_sql and not n.needs_retrieval
    assert Plan(route="sql").needs_sql and not Plan(route="sql").needs_retrieval


def test_review_filter_kwargs():
    rp = RetrievalPlan(max_score=2, category="x")
    assert rp.review_filter_kwargs() == {"max_score": 2, "category": "x"}


def test_result_to_dict_json_safe():
    ev = Evidence(ref="S1", kind="sql", citation="sql:abc", text="rows", data={"n": 1})
    r = AgentResult(
        run_id="r",
        question="q",
        answer="a [S1]",
        status="answered",
        evidence=[ev],
        calls=[LLMCall(node="plan", model="m", ok=True, retry_reasons=["http_503"], retry_wait_ms=500.0)],
        llm_retry_wait_ms=500.0,
        plan=Plan(route="sql", retrieval=RetrievalPlan(review_query="x")).to_dict(),
    )
    d = json.loads(json.dumps(r.to_dict()))
    assert d["evidence"][0]["ref"] == "S1"
    assert d["calls"][0]["node"] == "plan"
    assert d["calls"][0]["retry_reasons"] == ["http_503"]
    assert d["llm_retry_wait_ms"] == 500.0
    assert r.contexts() == ["rows"]


def test_config_from_settings():
    assert AgentConfig.from_settings(Settings(_env_file=None, rerank_enabled=False)).review_rerank is False
    assert AgentConfig.from_settings(Settings(_env_file=None)).max_llm_calls == 4


def test_package_import_is_lazy():
    code = (
        "import sys, warehouse_agent.agent; "
        "from warehouse_agent.agent.types import Turn; "
        "assert 'langgraph' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
