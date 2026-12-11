import logging

from warehouse_agent.agent.trace import NoopTracer, RecordingTracer, safe_tracer
from warehouse_agent.agent.types import LLMCall


def test_recording_tracer_order():
    t = RecordingTracer()
    call = LLMCall(node="plan", model="m", ok=True)
    t.start_run("r", "q?", {"a": 1})
    t.node_start("r", "plan")
    t.llm_start("r", "plan", "sys", "prompt!", "m")
    t.llm_call("r", "plan", "sys", "prompt!", None, call)
    t.node("r", "plan", {"i": 1}, {"o": 2}, 1.5, None)
    t.end_run("r", {"status": "answered"})
    assert [e[0] for e in t.events] == [
        "start_run", "node_start", "llm_start", "llm_call", "node", "end_run"
    ]
    assert t.events[1][1] == {"name": "plan"}
    assert t.events[2][1] == {"node": "plan", "model": "m", "system_len": 3, "prompt_len": 7}
    assert t.events[4][1] == {
        "name": "plan", "ms": 1.5, "error": None, "input": {"i": 1}, "output": {"o": 2}
    }
    assert t.events[3][1]["node"] == "plan" and t.events[3][1]["ok"] is True


def test_recording_tracer_llm_call_includes_retry_fields():
    t = RecordingTracer()
    call = LLMCall(
        node="sql", model="m", ok=True, retries=2, retry_reasons=["429", "503"],
        retry_wait_ms=1500.0,
    )
    t.llm_call("r", "sql", "s", "p", None, call)
    e = t.events[0][1]
    assert e["retries"] == 2 and e["retry_reasons"] == ["429", "503"]
    assert e["retry_wait_ms"] == 1500.0


def test_safe_tracer_tolerates_old_tracer(caplog):
    class Old:
        def start_run(self, *a): pass
        def node(self, *a): pass
        def llm_call(self, *a): pass
        def end_run(self, *a): pass

    t = safe_tracer(Old())
    with caplog.at_level(logging.WARNING):
        t.node_start("r", "plan")
        t.llm_start("r", "plan", "s", "p", "m")
    assert caplog.text == ""


def test_safe_tracer_swallows_start_hook_errors(caplog):
    class Boom(NoopTracer):
        def node_start(self, *a):
            raise RuntimeError("x")

        def llm_start(self, *a):
            raise RuntimeError("y")

    t = safe_tracer(Boom())
    with caplog.at_level(logging.WARNING):
        t.node_start("r", "plan")
        t.llm_start("r", "plan", "s", "p", "m")
    assert "tracer.node_start failed" in caplog.text and "tracer.llm_start failed" in caplog.text


def test_safe_tracer_none_is_noop():
    t = safe_tracer(None)
    assert isinstance(t, NoopTracer)
    t.start_run("r", "q", {})
    t.end_run("r", {})


def test_safe_tracer_swallows_and_logs(caplog):
    class Boom(NoopTracer):
        def node(self, *a, **k):
            raise RuntimeError("kaput")

    t = safe_tracer(Boom())
    with caplog.at_level(logging.WARNING):
        t.node("r", "n", {}, {}, 0.0, None)
    assert "tracer.node failed" in caplog.text
    assert "kaput" in caplog.text
