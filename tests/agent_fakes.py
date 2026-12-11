"""Fakes for the agent tests: retriever, SQL runner and planner JSON helpers."""

from __future__ import annotations

from warehouse_agent.agent.prompts import PLAN_SCHEMA
from warehouse_agent.retrieval.types import Hit
from warehouse_agent.sql.tool import SqlResult


def make_review(i, text, score=1, category="bed_bath_table", state="SP") -> Hit:
    return Hit(
        i, "review", f"r{i}:o{i}", 0, text,
        {
            "review_id": f"r{i}", "order_id": f"o{i}", "review_score": score,
            "review_date": "2018-01-02", "categories": [category], "customer_state": state,
        },
    )


def make_doc(file, section, text) -> Hit:
    return Hit(100, "knowledge", file, 0, text, {"file": file, "section": section})


class FakeRetriever:
    def __init__(self, knowledge=(), reviews=(), raises=None, empty_when_filtered=False):
        self.knowledge = list(knowledge)
        self.reviews = list(reviews)
        self.raises = raises
        self.empty_when_filtered = empty_when_filtered
        self.calls: list[tuple] = []
        self.closed = False

    def search(self, query, k=10, mode=None, filters=None, rerank=None):
        self.calls.append((query, k, filters, rerank))
        if self.raises:
            raise self.raises
        if filters is not None and filters.source == "knowledge":
            return self.knowledge[:k]
        if self.empty_when_filtered and filters is not None and filters != type(filters)(source="review"):
            return []
        return self.reviews[:k]

    def close(self):
        self.closed = True


class FakeSql:
    def __init__(self, result: SqlResult | Exception, consume_llm=True):
        self.result = result
        self.consume_llm = consume_llm
        self.calls: list[tuple] = []
        self.closed = False

    def ask(self, question, *, llm=None):
        self.calls.append((question, llm))
        if self.consume_llm and llm is not None:
            llm.complete("s", "p")  # simulates the generation call
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    def close(self):
        self.closed = True


def sql_ok(columns, rows, sql="SELECT 1", notes="def") -> SqlResult:
    return SqlResult("q", sql, list(columns), [list(r) for r in rows], len(rows), notes=notes)


def plan_json(route, **overrides) -> dict:
    d: dict = {}
    for k, spec in PLAN_SCHEMA["properties"].items():
        d[k] = 0 if spec["type"] == "integer" else ""
    d.update(route=route, language="en", standalone_question="q")
    d.update(overrides)
    return d
