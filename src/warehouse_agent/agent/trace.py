"""Tracer protocol for agent runs, plus a no-op, a recording fake and an error-proof wrapper.

Phase 5 can push node events to a queue; Phase 6 implements a Langfuse tracer. Tracing
must never break an answer, so the agent only ever holds a `safe_tracer(...)`.
"""

from __future__ import annotations

import logging
from typing import Protocol

from warehouse_agent.agent.types import LLMCall
from warehouse_agent.llm import LLMResponse

log = logging.getLogger(__name__)


class Tracer(Protocol):
    def start_run(self, run_id: str, question: str, metadata: dict) -> None: ...

    def node_start(self, run_id: str, name: str) -> None: ...

    def node(
        self, run_id: str, name: str, input: dict, output: dict, ms: float, error: str | None
    ) -> None: ...

    def llm_start(self, run_id: str, node: str, system: str, prompt: str, model: str) -> None: ...

    def llm_call(
        self,
        run_id: str,
        node: str,
        system: str,
        prompt: str,
        response: LLMResponse | None,
        call: LLMCall,
    ) -> None: ...

    def end_run(self, run_id: str, result: dict) -> None: ...


class NoopTracer:
    def start_run(self, run_id, question, metadata) -> None:
        pass

    def node_start(self, run_id, name) -> None:
        pass

    def llm_start(self, run_id, node, system, prompt, model) -> None:
        pass

    def node(self, run_id, name, input, output, ms, error) -> None:
        pass

    def llm_call(self, run_id, node, system, prompt, response, call) -> None:
        pass

    def end_run(self, run_id, result) -> None:
        pass


class RecordingTracer:
    """Keeps events in order, for tests."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def start_run(self, run_id, question, metadata) -> None:
        self.events.append(
            ("start_run", {"run_id": run_id, "question": question, "metadata": metadata})
        )

    def node_start(self, run_id, name) -> None:
        self.events.append(("node_start", {"name": name}))

    def llm_start(self, run_id, node, system, prompt, model) -> None:
        self.events.append(
            (
                "llm_start",
                {
                    "node": node,
                    "model": model,
                    "system_len": len(system),
                    "prompt_len": len(prompt),
                },
            )
        )

    def node(self, run_id, name, input, output, ms, error) -> None:
        self.events.append(
            ("node", {"name": name, "ms": ms, "error": error, "input": input, "output": output})
        )

    def llm_call(self, run_id, node, system, prompt, response, call) -> None:
        self.events.append(
            (
                "llm_call",
                {
                    "node": node,
                    "ok": call.ok,
                    "model": call.model,
                    "system_len": len(system),
                    "prompt_len": len(prompt),
                    "retries": call.retries,
                    "retry_reasons": list(call.retry_reasons),
                    "retry_wait_ms": call.retry_wait_ms,
                },
            )
        )

    def end_run(self, run_id, result) -> None:
        self.events.append(("end_run", {"run_id": run_id, "result": result}))


class _SafeTracer:
    def __init__(self, inner: Tracer):
        self._inner = inner

    def _call(self, method: str, *args) -> None:
        fn = getattr(self._inner, method, None)
        if fn is None:  # older tracers without the start hooks
            return
        try:
            fn(*args)
        except Exception:
            log.warning("tracer.%s failed; ignoring", method, exc_info=True)

    def start_run(self, run_id, question, metadata) -> None:
        self._call("start_run", run_id, question, metadata)

    def node_start(self, run_id, name) -> None:
        self._call("node_start", run_id, name)

    def llm_start(self, run_id, node, system, prompt, model) -> None:
        self._call("llm_start", run_id, node, system, prompt, model)

    def node(self, run_id, name, input, output, ms, error) -> None:
        self._call("node", run_id, name, input, output, ms, error)

    def llm_call(self, run_id, node, system, prompt, response, call) -> None:
        self._call("llm_call", run_id, node, system, prompt, response, call)

    def end_run(self, run_id, result) -> None:
        self._call("end_run", run_id, result)


def safe_tracer(t: Tracer | None) -> Tracer:
    """Wrap `t` so its exceptions are logged, not raised. None gives a NoopTracer."""
    if t is None:
        return NoopTracer()
    if isinstance(t, _SafeTracer):
        return t
    return _SafeTracer(t)
