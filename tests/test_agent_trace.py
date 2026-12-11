import logging

from warehouse_agent.agent.trace import NoopTracer, RecordingTracer, safe_tracer
from warehouse_agent.agent.types import LLMCall


def test_recording_tracer_order():
    t = RecordingTracer()
    call = LLMCall(node="plan", model="m", ok=True)
    t.start_run("r", "q?", {"a": 1})
    t.node("r", "plan", {"i": 1}, {"o": 2}, 1.5, None)
    t.llm_call("r", "plan", "sys", "prompt!", None, call)
    t.end_run("r", {"status": "answered"})
    assert [e[0] for e in t.events] == ["start_run", "node", "llm_call", "end_run"]
    assert t.events[1][1] == {
        "name": "plan", "ms": 1.5, "error": None, "input": {"i": 1}, "output": {"o": 2}
    }
    assert t.events[2][1] == {
        "node": "plan", "ok": True, "model": "m", "system_len": 3, "prompt_len": 7
    }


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
