"""`Agent`: the public entry point. `ask` never raises and always returns an `AgentResult`."""

from __future__ import annotations

import functools
import time
import uuid
from collections.abc import Sequence

from warehouse_agent.agent.budget import CallBudget
from warehouse_agent.agent.citations import strip_refs
from warehouse_agent.agent.graph import (
    RunContext,
    Searcher,
    SqlRunner,
    build_graph,
    plan_node,
)
from warehouse_agent.agent.prompts import message
from warehouse_agent.agent.trace import Tracer, safe_tracer
from warehouse_agent.agent.types import (
    AgentConfig,
    AgentResult,
    LLMCall,
    Plan,
    Turn,
)
from warehouse_agent.config import Settings, get_settings
from warehouse_agent.llm import LLM, get_llm

_WARMUP_QUERY = "entrega atrasada"
_CATEGORY_SQL = "SELECT product_category_name_english FROM category_translation ORDER BY 1"


class Agent:
    def __init__(
        self,
        llm: LLM,
        sql: SqlRunner | None,
        retriever: Searcher | None,
        *,
        config: AgentConfig = AgentConfig(),
        categories: Sequence[str] = (),
        knowledge_sections: Sequence[str] = (),
        tracer: Tracer | None = None,
        warnings: Sequence[str] = (),
        owned: Sequence = (),
    ):
        self.llm = llm
        self.sql = sql
        self.retriever = retriever
        self.config = config
        self.categories = list(categories)
        self.knowledge_sections = list(knowledge_sections)
        self.tracer = safe_tracer(tracer)
        self.warnings = list(warnings)
        self.owned = list(owned)
        self.graph = build_graph()  # compiled once; per-question state is in RunContext

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        llm: LLM | None = None,
        tracer: Tracer | None = None,
        trace_tags: Sequence[str] = (),
    ) -> Agent:
        from warehouse_agent.documents import knowledge_documents
        from warehouse_agent.sql.context import disk_source, retriever_source
        from warehouse_agent.sql.tool import SqlTool

        s = settings or get_settings()
        llm = llm or get_llm(s)
        warnings: list[str] = []

        retriever = None
        try:
            from warehouse_agent.retrieval import Retriever  # lazy: heavy imports

            retriever = Retriever.from_settings(s)
        except Exception as e:
            warnings.append(f"retrieval unavailable: {e}")

        if retriever is not None:
            knowledge = retriever_source(retriever)
        elif s.sql_knowledge != "pinned":
            knowledge = disk_source(s.knowledge_dir)
        else:
            knowledge = None
        sql = SqlTool.from_settings(s, llm=llm, knowledge=knowledge)

        categories: list[str] = []
        try:
            res = sql.run_sql(_CATEGORY_SQL)
            if not res.ok:
                raise RuntimeError(res.error)
            categories = [str(r[0]) for r in res.rows]
        except Exception as e:
            warnings.append(f"could not load categories: {e}")

        sections: list[str] = []
        try:
            for d in knowledge_documents(s.knowledge_dir):
                sections.append(f"{d.metadata['file']}#{d.metadata['section']}")
        except Exception as e:
            warnings.append(f"could not load knowledge sections: {e}")

        owned: list = [retriever, sql]
        if tracer is None and s.tracing == "langfuse":
            try:
                from warehouse_agent.agent.langfuse_tracer import build_tracer

                tracer = build_tracer(s, tags=tuple(trace_tags))
                if tracer is None:
                    warnings.append("tracing unavailable: see log (keys missing or Langfuse unreachable)")
            except Exception as e:
                tracer = None
                warnings.append(f"tracing unavailable: {type(e).__name__}: {e}"[:300])
            if tracer is not None:
                owned.append(tracer)  # closed last, so earlier closes can still trace

        return cls(
            llm,
            sql,
            retriever,
            config=AgentConfig.from_settings(s),
            categories=categories,
            knowledge_sections=sections,
            tracer=tracer,
            warnings=warnings,
            owned=owned,
        )

    def warmup(self) -> dict:
        """Load embedder + reranker and touch Postgres with one search. 0 LLM calls; never raises."""
        t0 = time.perf_counter()
        error: str | None = None
        if self.retriever is None:
            error = "retrieval unavailable"
        else:
            try:
                from warehouse_agent.retrieval.types import Filters

                self.retriever.search(_WARMUP_QUERY, k=1, filters=Filters(source="review"), rerank=True)
            except Exception as e:
                error = f"{type(e).__name__}: {e}"[:300]
        return {"ok": error is None, "ms": (time.perf_counter() - t0) * 1000, "error": error, "llm_calls": 0}

    # -- helpers --------------------------------------------------------------------------

    def _clean_history(self, history: Sequence[Turn]) -> list[Turn]:
        n = self.config.history_turns
        recent = list(history)[-n:] if n > 0 else []
        return [Turn(t.question, strip_refs(t.answer)) for t in recent]

    def _reject(self, run_id: str, question: str, error: str, start: float) -> AgentResult:
        return AgentResult(
            run_id=run_id,
            question=question,
            answer=f"I cannot answer this: {error}.",
            status="error",
            error=error,
            warnings=list(self.warnings),
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )

    def _context(self, budget: CallBudget, run_id: str, tracer: Tracer) -> RunContext:
        return RunContext(
            llm=self.llm,
            sql=self.sql,
            retriever=self.retriever,
            config=self.config,
            budget=budget,
            tracer=tracer,
            run_id=run_id,
            categories=self.categories,
            knowledge_sections=self.knowledge_sections,
        )

    # -- public ---------------------------------------------------------------------------

    def ask(
        self,
        question: str,
        history: Sequence[Turn] = (),
        *,
        tracer: Tracer | None = None,
        max_llm_calls: int | None = None,
    ) -> AgentResult:
        run_id = uuid.uuid4().hex
        start = time.perf_counter()
        tr = safe_tracer(tracer) if tracer is not None else self.tracer
        question = question if isinstance(question, str) else ""
        budget = CallBudget(max_llm_calls or self.config.max_llm_calls, run_id=run_id, tracer=tr)
        result: AgentResult
        try:
            tr.start_run(
                run_id, question, {"max_llm_calls": budget.max_calls, "history": len(history)}
            )
            if not question.strip():
                result = self._reject(run_id, question, "empty question", start)
            elif len(question) > self.config.max_question_chars:
                result = self._reject(
                    run_id,
                    question[:200],
                    f"question too long (max {self.config.max_question_chars} characters)",
                    start,
                )
            else:
                ctx = self._context(budget, run_id, tr)
                state = self.graph.invoke(
                    {"question": question.strip(), "history": self._clean_history(history)},
                    context=ctx,
                )
                result = self._build_result(run_id, question, state, budget, start)
        except Exception as e:
            result = AgentResult(
                run_id=run_id,
                question=question,
                answer=message("en", "tools_failed", details=f"{type(e).__name__}"),
                status="error",
                error=f"{type(e).__name__}: {e}"[:300],
                warnings=list(self.warnings),
                **budget.totals(),
                calls=list(budget.calls),
                elapsed_ms=(time.perf_counter() - start) * 1000,
            )
        try:
            tr.end_run(run_id, result.to_dict())
        except Exception:
            pass  # a tracer must never break an answer
        return result

    def _build_result(
        self, run_id: str, question: str, state: dict, budget: CallBudget, start: float
    ) -> AgentResult:
        plan: Plan | None = state.get("plan")
        report = state.get("report")
        draft = state.get("draft", "")
        canned_or_plan = state.get("answer_source") in ("canned", "plan")
        answer = draft if (report is None or canned_or_plan) else report.text
        status = state.get("status") or "error"
        error = state.get("error")
        if not answer.strip():
            answer = message(plan.language if plan else "en", "tools_failed", details="no answer")
            if status != "error":
                status, error = "error", error or "empty answer"
        sql = state.get("sql_result")
        evidence = state.get("evidence", [])
        used = report.used if (report is not None and not canned_or_plan) else []
        checks = (
            {
                "unknown_refs": report.unknown_refs,
                "uncited": report.uncited,
                "unsupported_numbers": report.unsupported_numbers,
            }
            if report is not None
            else {}
        )
        return AgentResult(
            run_id=run_id,
            question=question,
            answer=answer,
            status=status,
            route=plan.route if plan else None,
            language=plan.language if plan else None,
            citations=[{"ref": e.ref, "kind": e.kind, "citation": e.citation} for e in used],
            evidence=list(evidence),
            sql=sql.to_dict() if sql is not None else None,
            plan=plan.to_dict() if plan else None,
            checks=checks,
            warnings=[*self.warnings, *state.get("warnings", [])],
            error=error,
            **budget.totals(),
            calls=list(budget.calls),
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )

    def plan_only(
        self, question: str, history: Sequence[Turn] = (), *, tracer: Tracer | None = None
    ) -> tuple[Plan | None, list[LLMCall], list[str]]:
        """One planner call, no tools. For cheap routing evals."""
        run_id = uuid.uuid4().hex
        tr = safe_tracer(tracer) if tracer is not None else self.tracer
        budget = CallBudget(1, run_id=run_id, tracer=tr)
        ctx = self._context(budget, run_id, tr)
        tr.start_run(
            run_id,
            question,
            {"mode": "plan_only", "max_llm_calls": 1, "history": len(history)},
        )
        state = {"question": question.strip(), "history": self._clean_history(history)}
        out = plan_node(state, ctx)  # type: ignore[arg-type]
        warnings = [*self.warnings, *out.get("warnings", [])]
        if out.get("error"):
            warnings.append(f"planner failed: {out['error']}")
        plan = out.get("plan")
        try:
            tr.end_run(
                run_id,
                {
                    "plan": plan.to_dict() if plan else None,
                    "warnings": warnings,
                    "status": "planned" if plan else "error",
                    "route": plan.route if plan else None,
                    "llm_calls": len(budget.calls),
                },
            )
        except Exception:
            pass
        return out.get("plan"), list(budget.calls), warnings

    def close(self) -> None:
        for o in self.owned:
            close = getattr(o, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


@functools.cache
def default_agent() -> Agent:
    return Agent.from_settings()


def ask(question: str, history: Sequence[Turn] = ()) -> AgentResult:
    return default_agent().ask(question, history)
