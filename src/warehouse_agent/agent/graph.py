"""The agent graph: plan -> (sql) -> (retrieve) -> answer -> check -> finish.

LangGraph is used only here. Nodes are plain functions; per-question objects (LLM, budget,
tracer, tools) arrive through `RunContext`, so nothing per-question lives on shared objects.
Every LLM request goes through `ctx.budget.wrap(...)`, including the ones inside the SQL tool.
"""

from __future__ import annotations

import dataclasses
import operator
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from warehouse_agent.agent.budget import CallBudget
from warehouse_agent.agent.citations import CitationReport, check_answer
from warehouse_agent.agent.evidence import EvidenceLimits, build_evidence, render_evidence
from warehouse_agent.agent.plan import parse_plan
from warehouse_agent.agent.prompts import (
    ANSWER_SCHEMA,
    PLAN_SCHEMA,
    build_answer_prompt,
    build_plan_prompt,
    message,
)
from warehouse_agent.agent.trace import Tracer, safe_tracer
from warehouse_agent.agent.types import (
    AgentConfig,
    Evidence,
    Plan,
    RetrievalPlan,
    Status,
    Turn,
)
from warehouse_agent.llm import LLM, LLMError
from warehouse_agent.retrieval.types import Filters, Hit
from warehouse_agent.sql.tool import SqlResult


class SqlRunner(Protocol):
    def ask(self, question: str, *, llm: LLM | None = None) -> SqlResult: ...


class Searcher(Protocol):
    def search(self, query, k=10, mode=None, filters=None, rerank=None) -> list[Hit]: ...


@dataclass
class RunContext:
    llm: LLM
    sql: SqlRunner | None
    retriever: Searcher | None
    config: AgentConfig
    budget: CallBudget
    tracer: Tracer
    run_id: str
    categories: Sequence[str]
    knowledge_sections: Sequence[str]


class AgentState(TypedDict, total=False):
    question: str
    history: list[Turn]
    plan: Plan
    retrieval_plan: RetrievalPlan | None
    sql_result: SqlResult | None
    knowledge_hits: list[Hit]
    review_hits: list[Hit]
    evidence: list[Evidence]
    notes: Annotated[list[str], operator.add]  # shown to the answer LLM
    failures: Annotated[list[str], operator.add]  # tool errors; shown to answer LLM; => partial
    warnings: Annotated[list[str], operator.add]  # internal only
    draft: str
    insufficient: bool
    answer_source: Literal["llm", "fallback", "canned", "plan"]
    report: CitationReport
    status: Status
    error: str | None


def _lang(state: AgentState) -> str:
    plan = state.get("plan")
    return plan.language if plan else "en"


def _summary(d: dict) -> dict:
    """Small, JSON-safe view of a state dict for tracer events (counts, not content)."""
    out: dict = {}
    for k, v in d.items():
        if isinstance(v, (str, bytes)):
            out[k] = v if k in ("status", "answer_source", "error") else len(v)
        elif isinstance(v, (list, tuple, dict)):
            out[k] = len(v)
        elif isinstance(v, (bool, int, float)) or v is None:
            out[k] = v
        elif isinstance(v, Plan):
            out[k] = v.route
        elif isinstance(v, SqlResult):
            out[k] = "ok" if v.ok else f"error:{v.error_kind}"
        else:
            out[k] = type(v).__name__
    return out


def _detail(name: str, state: AgentState, out: dict) -> dict:
    """JSON-safe tool detail for tracing. No row values, no review text."""
    try:
        if name == "plan":
            plan = out.get("plan")
            return plan.to_dict() if plan else {}
        if name == "sql":
            res = out.get("sql_result")
            if res is None:
                return {}
            return {
                "sql": res.sql,
                "ok": res.ok,
                "error_kind": res.error_kind,
                "error": (res.error or "")[:200] or None,
                "columns": list(res.columns),
                "row_count": res.row_count,
                "truncated": res.truncated,
                "attempts": res.attempts,
                "llm_calls": res.llm_calls,
                "citation": res.citation(),
                "notes": (res.notes or "")[:200] or None,
            }
        if name == "retrieve":
            rp = out.get("retrieval_plan") or state.get("retrieval_plan")
            if rp is None:
                return {}
            return {
                "knowledge_query": rp.knowledge_query,
                "review_query": rp.review_query,
                "filters": rp.review_filter_kwargs(),
                "bind_from_sql": rp.bind_from_sql,
                "knowledge": [h.citation() for h in out.get("knowledge_hits", [])],
                "reviews": [
                    {"citation": h.citation(), "score": getattr(h, "score", None)}
                    for h in out.get("review_hits", [])
                ],
            }
        if name == "answer":
            return {
                "answer_source": out.get("answer_source"),
                "insufficient": bool(out.get("insufficient", False)),
                "evidence_refs": [e.ref for e in out.get("evidence", [])],
            }
        if name == "check":
            rep = out.get("report")
            if rep is None:
                return {}
            return {
                "unknown_refs": list(rep.unknown_refs),
                "uncited": rep.uncited,
                "unsupported_numbers": list(rep.unsupported_numbers),
            }
        if name == "finish":
            return {"status": out.get("status") or state.get("status")}
        return {}
    except Exception as e:
        return {"detail_error": type(e).__name__}


def _traced(name: str, fn: Callable[[AgentState, RunContext], dict]):
    """Time a node, emit a tracer event and turn any exception into a recorded failure."""

    def run(state: AgentState, runtime: Runtime[RunContext]) -> dict:
        ctx = runtime.context
        safe_tracer(ctx.tracer).node_start(ctx.run_id, name)
        start = time.perf_counter()
        error: str | None = None
        try:
            out = fn(state, ctx)
        except Exception as e:
            error = f"{name} failed: {type(e).__name__}: {e}"[:300]
            out = {"error": error} if name == "plan" else {"failures": [error]}
        ms = (time.perf_counter() - start) * 1000
        safe_tracer(ctx.tracer).node(
            ctx.run_id,
            name,
            _summary({k: state.get(k) for k in ("question", "status") if k in state}),
            {**_summary(out), "detail": _detail(name, state, out)},
            ms,
            error,
        )
        return out

    run.__name__ = f"node_{name}"
    return run


# --- nodes -------------------------------------------------------------------------------


def plan_node(state: AgentState, ctx: RunContext) -> dict:
    system, user = build_plan_prompt(
        state["question"],
        state.get("history", []),
        categories=ctx.categories,
        sections=ctx.knowledge_sections,
        history_turns=ctx.config.history_turns,
    )
    try:
        resp = ctx.budget.wrap(ctx.llm, "plan").complete(
            system, user, schema=PLAN_SCHEMA, max_tokens=ctx.config.plan_max_tokens
        )
    except LLMError as e:
        return {
            "error": f"{e.kind}: {e.message}"[:300],
            "draft": message("en", "llm_unavailable", kind=e.kind),
            "answer_source": "canned",
            "status": "error",
        }
    plan, warnings = parse_plan(resp.data, question=state["question"], categories=ctx.categories)
    return {"plan": plan, "retrieval_plan": plan.retrieval, "warnings": warnings}


def route_after_plan(state: AgentState) -> str:
    plan = state.get("plan")
    if state.get("error") or plan is None or plan.route == "none":
        return "finish"
    return "sql" if plan.needs_sql else "retrieve"


def sql_node(state: AgentState, ctx: RunContext) -> dict:
    plan = state["plan"]
    if ctx.sql is None:
        return {"sql_result": None, "failures": ["SQL tool unavailable"]}
    # reserve=1 always leaves one call for the answer node.
    res = ctx.sql.ask(plan.sql_question, llm=ctx.budget.wrap(ctx.llm, "sql", reserve=1))
    out: dict = {"sql_result": res}
    if not res.ok:
        if res.error_kind == "not_answerable":
            out["notes"] = [f"The SQL tool says this cannot be answered from the tables: {res.error}"]
            if state.get("retrieval_plan") is None:
                sq = plan.standalone_question or state["question"]
                out["retrieval_plan"] = RetrievalPlan(
                    review_query=sq[:300], knowledge_query=sq[:300]
                )
                out["warnings"] = ["sql not answerable; falling back to retrieval"]
        else:
            out["failures"] = [f"SQL tool failed ({res.error_kind}): {(res.error or '')[:200]}"]
    return out


def route_after_sql(state: AgentState) -> str:
    return "retrieve" if state.get("retrieval_plan") is not None else "answer"


def _bind(rp: RetrievalPlan, res: SqlResult | None, categories: Sequence[str]):
    """Fill category/customer_state from the first SQL row. Returns (plan, warning|None)."""
    if rp.bind_from_sql is None:
        return rp, None
    if res is None or not res.ok or not res.rows:
        return rp, f"bind_from_sql={rp.bind_from_sql}: no SQL row to bind from"
    word = "category" if rp.bind_from_sql == "category" else "state"
    for i, col in enumerate(res.columns):
        if word in col.lower():
            v = res.rows[0][i] if i < len(res.rows[0]) else None
            if not isinstance(v, str) or not v:
                break
            if rp.bind_from_sql == "category":
                if categories and v not in categories:
                    break
                return dataclasses.replace(rp, category=v), None
            if len(v) == 2 and v.isalpha():
                return dataclasses.replace(rp, customer_state=v.upper()), None
            break
    return rp, f"bind_from_sql={rp.bind_from_sql}: no usable column value; searching unbound"


def retrieve_node(state: AgentState, ctx: RunContext) -> dict:
    rp = state.get("retrieval_plan")
    out: dict = {"knowledge_hits": [], "review_hits": []}
    if rp is None:
        return out
    if ctx.retriever is None:
        out["failures"] = ["search is unavailable (Postgres down?)"]
        return out
    cfg = ctx.config
    notes: list[str] = []
    failures: list[str] = []
    warnings: list[str] = []

    rp, w = _bind(rp, state.get("sql_result"), ctx.categories)
    if w:
        warnings.append(w)

    if rp.knowledge_query and cfg.knowledge_k > 0:
        try:
            out["knowledge_hits"] = ctx.retriever.search(
                rp.knowledge_query,
                k=cfg.knowledge_k,
                filters=Filters(source="knowledge"),
                rerank=False,
            )
        except Exception as e:
            failures.append(f"knowledge search failed: {type(e).__name__}")

    if rp.review_query:
        try:
            try:
                f = Filters(source="review", **rp.review_filter_kwargs())
            except ValueError as e:
                warnings.append(f"invalid review filters ({e}); searching unfiltered")
                f = Filters(source="review")
            hits = ctx.retriever.search(
                rp.review_query, k=cfg.review_k, filters=f, rerank=cfg.review_rerank
            )
            if not hits and f != Filters(source="review"):
                hits = ctx.retriever.search(
                    rp.review_query,
                    k=cfg.review_k,
                    filters=Filters(source="review"),
                    rerank=cfg.review_rerank,
                )
                if hits:
                    notes.append("No reviews matched the filters; these reviews are unfiltered.")
            out["review_hits"] = hits
        except Exception as e:
            failures.append(f"review search failed: {type(e).__name__}")

    if notes:
        out["notes"] = notes
    if failures:
        out["failures"] = failures
    if warnings:
        out["warnings"] = warnings
    return out


def fallback_answer(language: str, reason: str, evidence: Sequence[Evidence]) -> str:
    """Deterministic evidence summary used when the answer LLM is unavailable."""
    lines = [message(language, "fallback_header", reason=reason)]
    for e in evidence:
        if e.kind == "sql":
            d = e.data
            lines.append(f"Definition: {d.get('notes') or 'not stated'}")
            cols = d.get("columns") or []
            if cols:
                lines.append("| " + " | ".join(str(c) for c in cols) + " |")
                lines.append("|" + "---|" * len(cols))
                for row in (d.get("rows") or [])[:10]:
                    cells = [str(c).replace("|", "/").replace("\n", " ")[:80] for c in row]
                    lines.append("| " + " | ".join(cells) + " |")
            lines[-1] += f" [{e.ref}]"
    for e in evidence:
        if e.kind == "knowledge":
            lines.append(f"- {e.data.get('section', '')} [{e.ref}]")
    reviews = [e for e in evidence if e.kind == "review"][:5]
    for e in reviews:
        text = " ".join(str(e.data.get("content", "")).split())[:150]
        lines.append(f'- "{text}" (score {e.data.get("review_score", "?")}/5) [{e.ref}]')
    return "\n".join(lines)


def answer_node(state: AgentState, ctx: RunContext) -> dict:
    plan = state["plan"]
    lang = plan.language
    evidence, w = build_evidence(
        state.get("sql_result"),
        state.get("knowledge_hits", []),
        state.get("review_hits", []),
        EvidenceLimits.from_config(ctx.config),
    )
    out: dict = {"evidence": evidence}
    if w:
        out["warnings"] = list(w)
    failures = state.get("failures", [])
    if not evidence:
        if failures:
            joined = "; ".join(failures)
            out.update(
                draft=message(lang, "tools_failed", details=joined),
                answer_source="canned",
                status="error",
                error=joined[:300],
            )
        else:
            out.update(
                draft=message(lang, "no_data"), answer_source="canned", status="unanswerable"
            )
        return out
    if ctx.budget.remaining < 1:
        out.update(
            draft=fallback_answer(lang, "LLM call cap reached", evidence),
            answer_source="fallback",
        )
        return out
    system, user = build_answer_prompt(
        state["question"],
        plan.standalone_question,
        lang,
        render_evidence(evidence),
        [*state.get("notes", []), *failures],
    )
    reason = ""
    try:
        resp = ctx.budget.wrap(ctx.llm, "answer").complete(
            system, user, schema=ANSWER_SCHEMA, max_tokens=ctx.config.answer_max_tokens
        )
        data = resp.data
        if isinstance(data, dict) and isinstance(data.get("answer"), str):
            out.update(
                draft=data["answer"],
                insufficient=bool(data.get("insufficient")),
                answer_source="llm",
            )
            return out
        reason = "the model returned an invalid answer"
    except LLMError as e:
        reason = f"{e.kind}: {e.message}"[:200]
    out.update(draft=fallback_answer(lang, reason, evidence), answer_source="fallback")
    out["warnings"] = [*out.get("warnings", []), f"answer fallback: {reason}"]
    return out


def check_node(state: AgentState, ctx: RunContext) -> dict:
    draft = state.get("draft", "")
    if state.get("answer_source") == "canned":
        return {"report": CitationReport(text=draft)}
    report = check_answer(
        draft, state.get("evidence", []), question=state["question"], language=_lang(state)
    )
    return {"report": report}


def finish_node(state: AgentState, ctx: RunContext) -> dict:
    if state.get("status"):
        return {}
    plan = state.get("plan")
    if plan is None or state.get("error"):  # planner crashed before setting a status
        return {"status": "error"}
    if plan.route == "none":
        return {
            "draft": plan.reply,
            "answer_source": "plan",
            "status": plan.none_reason or "unanswerable",
        }
    if state.get("insufficient"):
        return {"status": "partial" if state.get("evidence") else "unanswerable"}
    if state.get("failures") or state.get("answer_source") == "fallback":
        return {"status": "partial"}
    return {"status": "answered"}


def build_graph():
    """Compile the graph once. No checkpointer: history is owned by the caller."""
    g = StateGraph(AgentState, context_schema=RunContext)
    for name, fn in (
        ("plan", plan_node),
        ("sql", sql_node),
        ("retrieve", retrieve_node),
        ("answer", answer_node),
        ("check", check_node),
        ("finish", finish_node),
    ):
        g.add_node(name, _traced(name, fn))
    g.add_edge(START, "plan")
    g.add_conditional_edges(
        "plan", route_after_plan, {"sql": "sql", "retrieve": "retrieve", "finish": "finish"}
    )
    g.add_conditional_edges("sql", route_after_sql, {"retrieve": "retrieve", "answer": "answer"})
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", "check")
    g.add_edge("check", "finish")
    g.add_edge("finish", END)
    return g.compile()
