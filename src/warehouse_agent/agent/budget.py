"""Per-question LLM call budget. One `CallBudget` per `Agent.ask`, never shared.

It counts *attempts* (before sending), not completions: a failed request may still have
used free-tier quota, so the conservative count is the right one. Every attempt becomes
one `LLMCall` record and one tracer event.
"""

from __future__ import annotations

import time

from warehouse_agent.agent.trace import Tracer, safe_tracer
from warehouse_agent.agent.types import LLMCall
from warehouse_agent.llm import LLM, JSONSchema, LLMError, LLMResponse


class CallBudget:
    def __init__(self, max_calls: int, *, run_id: str = "", tracer: Tracer | None = None):
        self.max_calls = max_calls
        self.run_id = run_id
        self.tracer = safe_tracer(tracer)
        self.used = 0
        self.calls: list[LLMCall] = []

    @property
    def remaining(self) -> int:
        return max(0, self.max_calls - self.used)

    def wrap(self, llm: LLM, node: str, *, reserve: int = 0) -> BudgetedLLM:
        """`reserve` keeps that many calls free for later nodes (e.g. the answer call)."""
        return BudgetedLLM(self, llm, node, reserve)

    def totals(self) -> dict:
        return {
            "llm_calls": len(self.calls),
            "llm_retries": sum(c.retries for c in self.calls),
            "llm_retry_wait_ms": sum(c.retry_wait_ms for c in self.calls),
            "input_tokens": sum(c.input_tokens or 0 for c in self.calls),
            "output_tokens": sum(c.output_tokens or 0 for c in self.calls),
        }


class BudgetedLLM:
    """Satisfies the LLM protocol; enforces and records the budget."""

    def __init__(self, budget: CallBudget, inner: LLM, node: str, reserve: int = 0):
        self.budget = budget
        self.inner = inner
        self.node = node
        self.reserve = reserve
        self.name = inner.name

    def complete(
        self,
        system: str,
        prompt: str,
        *,
        schema: JSONSchema | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        b = self.budget
        if b.used + 1 + self.reserve > b.max_calls:
            raise LLMError("budget", f"LLM call cap of {b.max_calls} reached at node {self.node}")
        b.used += 1
        b.tracer.llm_start(b.run_id, self.node, system, prompt, self.name)
        start = time.perf_counter()
        try:
            resp = self.inner.complete(system, prompt, schema=schema, max_tokens=max_tokens)
        except Exception as e:
            kind = e.kind if isinstance(e, LLMError) else type(e).__name__
            msg = e.message if isinstance(e, LLMError) else str(e)
            call = LLMCall(
                node=self.node,
                model=self.name,
                ok=False,
                ms=(time.perf_counter() - start) * 1000,
                error=f"{kind}: {msg}"[:200],
                retries=getattr(e, "retries", 0) if isinstance(e, LLMError) else 0,
                retry_reasons=list(getattr(e, "retry_reasons", ())) if isinstance(e, LLMError) else [],
                retry_wait_ms=getattr(e, "retry_wait_ms", 0.0) if isinstance(e, LLMError) else 0.0,
            )
            b.calls.append(call)
            b.tracer.llm_call(b.run_id, self.node, system, prompt, None, call)
            raise
        call = LLMCall(
            node=self.node,
            model=resp.model,
            ok=True,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            retries=resp.retries,
            retry_reasons=list(resp.retry_reasons),
            retry_wait_ms=resp.retry_wait_ms,
            ms=(time.perf_counter() - start) * 1000,
        )
        b.calls.append(call)
        b.tracer.llm_call(b.run_id, self.node, system, prompt, resp, call)
        return resp
