import pytest

from warehouse_agent.agent.budget import CallBudget
from warehouse_agent.agent.trace import NoopTracer, RecordingTracer, safe_tracer
from warehouse_agent.llm import FakeLLM, LLMError, LLMResponse


def test_cap_enforced():
    fake = FakeLLM([{"a": 1}, {"a": 2}, {"a": 3}])
    b = CallBudget(2)
    llm = b.wrap(fake, "plan")
    llm.complete("s", "p")
    llm.complete("s", "p")
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "p")
    assert ei.value.kind == "budget"
    assert len(fake.calls) == 2
    assert b.used == 2
    assert len(b.calls) == 2
    assert b.remaining == 0


def test_reserve():
    fake = FakeLLM([{"a": 1}, {"a": 2}])
    b = CallBudget(3)
    b.used = 1
    llm = b.wrap(fake, "sql", reserve=1)
    llm.complete("s", "p")
    assert b.used == 2
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "p")
    assert ei.value.kind == "budget"
    assert len(fake.calls) == 1


def test_failed_call_recorded_and_reraised():
    b = CallBudget(3)
    llm = b.wrap(FakeLLM([LLMError("rate_limit", "q")]), "plan")
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "p")
    assert ei.value.kind == "rate_limit"
    assert b.used == 1
    assert b.calls[0].ok is False
    assert "rate_limit" in b.calls[0].error


def test_non_llm_exception_recorded():
    b = CallBudget(3)
    llm = b.wrap(FakeLLM([ValueError("boom")]), "plan")
    with pytest.raises(ValueError):
        llm.complete("s", "p")
    assert b.used == 1
    assert not b.calls[0].ok
    assert "boom" in b.calls[0].error


class _Inner:
    name = "inner"

    def complete(self, system, prompt, *, schema=None, max_tokens=None):
        return LLMResponse(
            text="{}", data={}, model="m", input_tokens=10, output_tokens=5, retries=2
        )


def test_tokens_and_retries():
    b = CallBudget(4)
    b.wrap(_Inner(), "plan").complete("s", "p")
    assert b.totals() == {
        "llm_calls": 1, "llm_retries": 2, "input_tokens": 10, "output_tokens": 5
    }
    assert b.calls[0].node == "plan"
    assert b.calls[0].model == "m"
    assert b.calls[0].ok


def test_name_and_kwargs_pass_through():
    fake = FakeLLM([{"a": 1}])
    llm = CallBudget(2).wrap(fake, "plan")
    assert llm.name == "fake"
    schema = {"type": "object"}
    llm.complete("sys", "pr", schema=schema, max_tokens=77)
    assert fake.calls[0] == {"system": "sys", "prompt": "pr", "schema": schema, "max_tokens": 77}


def test_tracer_gets_every_attempt():
    rec = RecordingTracer()
    b = CallBudget(3, run_id="r1", tracer=rec)
    b.wrap(FakeLLM([{"a": 1}, LLMError("api", "x")]), "plan").complete("s", "p")
    with pytest.raises(LLMError):
        b.wrap(FakeLLM([LLMError("api", "x")]), "answer").complete("s", "p")
    events = [e for e in rec.events if e[0] == "llm_call"]
    assert [(e[1]["node"], e[1]["ok"]) for e in events] == [("plan", True), ("answer", False)]


def test_raising_tracer_does_not_break_complete():
    class Boom(NoopTracer):
        def llm_call(self, *a, **k):
            raise RuntimeError("x")

    b = CallBudget(2, tracer=safe_tracer(Boom()))
    assert b.wrap(FakeLLM([{"a": 1}]), "plan").complete("s", "p").data == {"a": 1}
    # Unwrapped tracer is also made safe by the budget itself.
    b2 = CallBudget(2, tracer=Boom())
    assert b2.wrap(FakeLLM([{"a": 1}]), "plan").complete("s", "p").data == {"a": 1}
