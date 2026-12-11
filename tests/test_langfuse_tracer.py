import json
import logging
import subprocess
import sys
import time
import uuid
from types import SimpleNamespace

import pytest
from langfuse_fakes import FakeLangfuse, fake_propagate

from warehouse_agent.agent.langfuse_tracer import (
    NODE_TYPES,
    LangfuseTracer,
    _clip,
    build_tracer,
)
from warehouse_agent.agent.types import LLMCall
from warehouse_agent.config import Settings

RID = "a" * 32


def mk(**kw):
    c = FakeLangfuse()
    return c, LangfuseTracer(c, propagate=fake_propagate, tags=("agent", "x"), **kw)


def call(**kw):
    base = dict(node="plan", model="gem", ok=True, input_tokens=10, output_tokens=5, ms=12.0)
    base.update(kw)
    return LLMCall(**base)


def resp(text='{"a": 1}', data=None):
    return SimpleNamespace(text=text, data=data)


def drive(t, rid=RID, nodes=("plan", "sql", "answer"), question="q?"):
    t.start_run(rid, question, {"mode": "full"})
    for n in nodes:
        t.node_start(rid, n)
        t.llm_start(rid, n, "SYS", "PROMPT", "gem")
        t.llm_call(rid, n, "SYS", "PROMPT", resp(data={"k": "v"}), call(node=n))
        t.node(rid, n, {"i": 1}, {"o": 2, "detail": {"x": 1}}, 5.0, None)
    for n in ("check", "finish"):
        t.node_start(rid, n)
        t.node(rid, n, {}, {}, 1.0, None)
    t.end_run(rid, {"answer": "ANS", "status": "answered", "route": "sql", "citations": [],
                    "checks": {}, "llm_calls": 3})


def test_tree_and_types():
    c, t = mk()
    drive(t)
    root = c.roots[0]
    assert root.as_type == "agent"
    assert root.kw["trace_context"] == {"trace_id": RID}
    nodes = [ch for ch in root.children if ch.name != "result"]
    assert [n.name for n in nodes] == ["plan", "sql", "answer", "check", "finish"]
    assert [n.as_type for n in nodes] == [NODE_TYPES[n.name] for n in nodes]
    for n in nodes[:3]:
        (g,) = n.children
        assert g.name == f"{n.name}.llm" and g.as_type == "generation"
        assert g.created_seq < g.ended_seq < n.ended_seq
    assert all(o.ended for o in c.all)


def test_generation_payload():
    c, t = mk()
    t.start_run(RID, "q", {})
    t.node_start(RID, "plan")
    t.llm_start(RID, "plan", "SYS", "PROMPT", "gem")
    t.llm_call(RID, "plan", "SYS", "PROMPT", resp(),
               call(retries=2, retry_reasons=["429", "503"], retry_wait_ms=1500.0))
    g = c.roots[0].children[0].children[0]
    m = g.merged()
    assert m["model"] == "gem"
    assert m["usage_details"] == {"input": 10, "output": 5}
    assert m["metadata"]["retry_reasons"] == ["429", "503"]
    assert m["metadata"]["retry_wait_ms"] == 1500.0
    assert [x["role"] for x in m["input"]] == ["system", "user"]
    assert m["output"] == {"a": 1} or m["output"] == '{"a": 1}'


def test_failed_llm_call_error_level():
    c, t = mk()
    t.start_run(RID, "q", {})
    t.llm_start(RID, "plan", "s", "p", "gem")
    t.llm_call(RID, "plan", "s", "p", None, call(ok=False, error="rate_limit: q"))
    g = c.roots[0].children[0]
    assert g.merged()["level"] == "ERROR"
    assert "rate_limit" in g.merged()["status_message"]


def test_node_error_level():
    c, t = mk()
    t.start_run(RID, "q", {})
    t.node_start(RID, "sql")
    t.node(RID, "sql", {}, {}, 1.0, "boom")
    n = c.roots[0].children[0]
    assert n.merged()["level"] == "ERROR" and "boom" in n.merged()["status_message"]


def test_start_tags_and_end_tags():
    c, t = mk()
    drive(t)
    root = c.roots[0]
    assert root.propagated["tags"] == ["agent", "x"]
    assert root.propagated["trace_name"] == "ask"
    (res,) = [ch for ch in root.children if ch.name == "result"]
    assert res.propagated["tags"] == ["route:sql", "status:answered"]
    m = root.merged()
    assert m["output"]["answer"] == "ANS" and m["output"]["status"] == "answered"
    assert m["metadata"]["llm_calls"] == 3
    assert root.trace_io  # set_trace_io called


def test_bind_merges_and_shares():
    c, t = mk()
    b = t.bind(tags=["eval", "case:a01"], session_id="run1", trace_name="eval/a01",
               metadata={"case_id": "a01"})
    assert b.client is c
    b.start_run(RID, "q", {})
    p = c.roots[0].propagated
    assert p["tags"] == ["agent", "x", "eval", "case:a01"]
    assert p["session_id"] == "run1" and p["trace_name"] == "eval/a01"
    assert p["metadata"] == {"case_id": "a01"}
    assert c.roots[0].name == "eval/a01"
    assert t.tags == ["agent", "x"] and t.session_id is None and t.trace_name == "ask"
    b.end_run(RID, {})  # shared registry
    assert c.roots[0].ended


def test_capture_content_false():
    c, t = mk(capture_content=False)
    t.start_run(RID, "QMARK", {})
    t.node_start(RID, "plan")
    t.llm_start(RID, "plan", "SMARK", "PMARK", "gem")
    t.llm_call(RID, "plan", "SMARK", "PMARK", resp(text="RMARK"), call())
    t.node(RID, "plan", {}, {}, 1.0, None)
    t.end_run(RID, {"answer": "AMARK", "status": "answered"})
    blob = json.dumps(
        [[o.kw, o.updates] for o in c.all], default=str
    )
    for mark in ("QMARK", "SMARK", "PMARK", "RMARK", "AMARK"):
        assert mark not in blob
    assert {"chars": 5} in [o.kw["input"]["question"] for o in c.roots]


def test_clip_long_prompt():
    c, t = mk(max_chars=1000)
    t.start_run(RID, "q", {})
    t.llm_start(RID, "plan", "s", "x" * 50_000, "gem")
    g = c.roots[0].children[0]
    assert len(g.kw["input"][1]["content"]) <= 1000 + 40
    assert "truncated" in g.kw["input"][1]["content"]
    assert _clip({"a": ["y" * 30]}, 10)["a"][0].startswith("y" * 10 + "…")


def test_missing_start_events_backward_compat():
    c, t = mk()
    t.start_run(RID, "q", {})
    t.node(RID, "plan", {}, {}, 1.0, None)
    t.llm_call(RID, "plan", "s", "p", resp(), call())
    names = [o.name for o in c.roots[0].children]
    assert names == ["plan", "plan.llm"]
    assert all(o.ended for o in c.roots[0].children)


def test_unknown_run_ignored():
    c, t = mk()
    t.node_start("nope", "plan")
    t.llm_start("nope", "plan", "s", "p", "m")
    t.llm_call("nope", "plan", "s", "p", None, call())
    t.node("nope", "plan", {}, {}, 1.0, None)
    t.end_run("nope", {})
    assert c.all == []


def test_end_run_closes_leftovers():
    c, t = mk()
    t.start_run(RID, "q", {})
    t.node_start(RID, "sql")
    t.llm_start(RID, "sql", "s", "p", "m")
    t.end_run(RID, {"status": "error"})
    n = c.roots[0].children[0]
    assert n.ended and n.merged()["level"] == "WARNING"
    assert n.children[0].ended and n.children[0].merged()["level"] == "WARNING"
    assert c.roots[0].ended


def test_invalid_run_id_has_no_trace_context():
    c, t = mk()
    t.start_run("not-hex", "q", {})
    assert "trace_context" not in c.roots[0].kw


def test_registry_capped():
    c, t = mk()
    for i in range(205):
        t.start_run(f"{i:032x}", "q", {})
    assert len(t._runs) == 200
    assert c.roots[0].ended and c.roots[0].merged()["level"] == "WARNING"


def test_client_errors_swallowed(caplog):
    c, t = mk()
    c.fail_start = True
    with caplog.at_level(logging.WARNING):
        assert t.start_run(RID, "q", {}) is None
        assert t.node_start(RID, "plan") is None
        assert t.llm_start(RID, "plan", "s", "p", "m") is None
        assert t.llm_call(RID, "plan", "s", "p", None, call()) is None
        assert t.node(RID, "plan", {}, {}, 1.0, None) is None
        assert t.end_run(RID, {}) is None
    warns = [r for r in caplog.records if "start_run failed" in r.message]
    assert len(warns) == 1  # rate limited


def test_score_boolean_and_numeric():
    c, t = mk()
    t.score(RID, "faith", 0.5, comment="c")
    t.score(RID, "ok", True)
    assert c.scores == [
        dict(name="faith", value=0.5, trace_id=RID, data_type="NUMERIC", comment="c"),
        dict(name="ok", value=1.0, trace_id=RID, data_type="BOOLEAN", comment=None),
    ]


def test_flush_bounded():
    import threading

    c, t = mk()
    c.flush_block = threading.Event()
    t0 = time.monotonic()
    assert t.flush(timeout=0.1) is False
    assert time.monotonic() - t0 < 0.5
    c.flush_block.set()


def test_close_idempotent():
    c, t = mk()
    t.close()
    t.bind().close()
    t.close()
    assert c.shutdowns == 1


def test_build_tracer_none_does_not_import_langfuse():
    code = (
        "import sys; from warehouse_agent.config import Settings; "
        "from warehouse_agent.agent.langfuse_tracer import build_tracer; "
        "assert build_tracer(Settings(_env_file=None)) is None; "
        "assert 'langfuse' not in sys.modules"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def _settings(**kw):
    base = dict(tracing="langfuse", langfuse_public_key="pk-lf-x",
                langfuse_secret_key="sk-lf-secret-xyz")
    base.update(kw)
    return Settings(_env_file=None, **base)


def test_build_tracer_missing_keys(caplog):
    with caplog.at_level(logging.WARNING):
        assert build_tracer(Settings(_env_file=None, tracing="langfuse"),
                            probe=lambda h, t: True) is None
    assert "LANGFUSE_PUBLIC_KEY/SECRET_KEY not set" in caplog.text


def test_build_tracer_probe_down(caplog):
    with caplog.at_level(logging.WARNING):
        assert build_tracer(_settings(), probe=lambda h, t: False) is None
    assert "Langfuse unreachable" in caplog.text
    assert "sk-lf-secret-xyz" not in caplog.text


def test_build_tracer_probe_skipped_when_timeout_zero():
    def boom(h, t):
        raise AssertionError("probe called")

    t = build_tracer(_settings(langfuse_probe_timeout_seconds=0), client=FakeLangfuse(),
                     probe=boom)
    assert t is not None


def test_build_tracer_constructor_args(monkeypatch):
    import langfuse

    seen = {}

    class Rec(FakeLangfuse):
        def __init__(self, **kw):
            super().__init__()
            seen.update(kw)

    monkeypatch.setattr(langfuse, "Langfuse", Rec)
    s = _settings(langfuse_host="http://h:1", langfuse_timeout_seconds=4,
                  langfuse_flush_interval_seconds=1.5, langfuse_environment="eval",
                  langfuse_sample_rate=0.5, tracing_max_field_chars=500,
                  tracing_capture_content=False, langfuse_shutdown_timeout_seconds=2.0)
    t = build_tracer(s, tags=("cli",), probe=lambda h, to: True)
    assert seen == dict(public_key="pk-lf-x", secret_key="sk-lf-secret-xyz",
                        base_url="http://h:1", timeout=4, flush_interval=1.5,
                        environment="eval", sample_rate=0.5, tracing_enabled=True)
    assert t.tags == ["agent", "cli"] and t.max_chars == 500
    assert t.capture_content is False and t.shutdown_timeout == 2.0
    assert t._propagate is langfuse.propagate_attributes


def test_build_tracer_constructor_error_returns_none(monkeypatch, caplog):
    import langfuse

    def bad(**kw):
        raise RuntimeError("sk-lf-secret-xyz leaked?")

    monkeypatch.setattr(langfuse, "Langfuse", bad)
    with caplog.at_level(logging.WARNING):
        assert build_tracer(_settings(), probe=lambda h, t: True) is None
    assert "sk-lf-secret-xyz" not in caplog.text


def test_real_sdk_offline_export():
    pytest.importorskip("langfuse")
    from langfuse import Langfuse, propagate_attributes
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    t0 = time.monotonic()
    exp = InMemorySpanExporter()
    client = Langfuse(
        public_key=f"pk-lf-test-{uuid.uuid4().hex}",
        secret_key="sk-lf-test",
        base_url="http://127.0.0.1:9",
        tracer_provider=TracerProvider(),
        span_exporter=exp,
    )
    t = LangfuseTracer(client, propagate=propagate_attributes, tags=("agent", "x"))
    rid = uuid.uuid4().hex
    t.start_run(rid, "q?", {"mode": "full"})
    t.node_start(rid, "plan")
    t.llm_start(rid, "plan", "SYS", "PROMPT", "gem")
    t.llm_call(rid, "plan", "SYS", "PROMPT", resp(), call())
    t.node(rid, "plan", {"i": 1}, {"o": 2}, 3.0, None)
    t.node_start(rid, "sql")
    t.node(rid, "sql", {}, {}, 1.0, None)
    t.end_run(rid, {"answer": "A", "status": "answered", "route": "sql"})
    client.flush()
    spans = {s.name: s for s in exp.get_finished_spans()}
    assert {"ask", "plan", "plan.llm", "sql", "result"} <= set(spans)
    assert spans["plan.llm"].attributes["langfuse.observation.type"] == "generation"
    assert all(s.context.trace_id == int(rid, 16) for s in spans.values())
    assert "agent" in spans["ask"].attributes["langfuse.trace.tags"]
    assert "route:sql" in spans["result"].attributes["langfuse.trace.tags"]
    client.shutdown()
    assert time.monotonic() - t0 < 5
