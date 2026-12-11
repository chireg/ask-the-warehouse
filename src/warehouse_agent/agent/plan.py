"""Turn planner JSON into a validated Plan, with a safe fallback."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date

from warehouse_agent.agent.prompts import message
from warehouse_agent.agent.types import Plan, RetrievalPlan

_ROUTES = ("sql", "retrieval", "both", "none")
_NONE_REASONS = ("off_topic", "unanswerable", "clarify")
_LANG = re.compile(r"^[a-z]{2,3}$")
_REGIONAL = re.compile(r"^([a-z]{2,3})[-_][a-z0-9]{2,4}$")
_INVALID = "planner output invalid; searching reviews and docs"


def _str(data: dict, key: str) -> str:
    v = data.get(key)
    return v.strip() if isinstance(v, str) else ""


def _language(raw: str) -> str:
    s = raw.strip().lower()
    if _LANG.match(s):
        return s
    m = _REGIONAL.match(s)  # pt-BR -> pt
    return m.group(1) if m else "en"


def _score(v: object) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 5 else None


def _date(s: str) -> str | None:
    try:
        return date.fromisoformat(s).isoformat()
    except ValueError:
        return None


def _fallback(question: str) -> tuple[Plan, list[str]]:
    plan = Plan(
        route="retrieval",
        language="en",
        standalone_question=question,
        retrieval=RetrievalPlan(review_query=question[:300], knowledge_query=question[:300]),
    )
    return plan, [_INVALID]


def parse_plan(
    data: dict | None, *, question: str, categories: Sequence[str]
) -> tuple[Plan, list[str]]:
    if not isinstance(data, dict) or data.get("route") not in _ROUTES:
        return _fallback(question)
    warnings: list[str] = []
    route = data["route"]
    language = _language(_str(data, "language"))
    standalone = _str(data, "standalone_question") or question

    sql_question = ""
    if route in ("sql", "both"):
        sql_question = _str(data, "sql_question")
        if not sql_question:
            sql_question = standalone
            warnings.append("planner gave no sql_question; using the standalone question")
        sql_question = sql_question[:500]

    retrieval = None
    if route in ("retrieval", "both"):
        min_s, max_s = _score(data.get("min_score")), _score(data.get("max_score"))
        if min_s is not None and max_s is not None and min_s > max_s:
            warnings.append("min_score > max_score; dropped both")
            min_s = max_s = None

        category = _str(data, "category") or None
        if category and categories:
            canon = {c.lower(): c for c in categories}.get(category.lower())
            if canon is None:
                warnings.append(f"unknown category {category!r}; dropped")
            category = canon

        state = _str(data, "customer_state")
        if state and not (len(state) == 2 and state.isalpha()):
            warnings.append(f"invalid customer_state {state!r}; dropped")
            state = ""

        d_from, d_to = _str(data, "date_from"), _str(data, "date_to")
        date_from = _date(d_from) if d_from else None
        date_to = _date(d_to) if d_to else None
        if d_from and date_from is None:
            warnings.append(f"invalid date_from {d_from!r}; dropped")
        if d_to and date_to is None:
            warnings.append(f"invalid date_to {d_to!r}; dropped")
        if date_from and date_to and date_from > date_to:
            warnings.append("date_from > date_to; dropped both")
            date_from = date_to = None

        bind = data.get("bind_from_sql") if route == "both" else None
        if bind not in ("category", "customer_state"):
            bind = None

        review_q, know_q = _str(data, "review_query")[:300], _str(data, "knowledge_query")[:300]
        if not review_q and not know_q:
            review_q = standalone[:300]
            warnings.append("planner gave no search queries; searching reviews with the question")

        retrieval = RetrievalPlan(
            review_query=review_q,
            knowledge_query=know_q,
            min_score=min_s,
            max_score=max_s,
            category=category,
            customer_state=state.upper() or None,
            date_from=date_from,
            date_to=date_to,
            bind_from_sql=bind,
        )

    none_reason = None
    reply = ""
    if route == "none":
        none_reason = data.get("none_reason")
        if none_reason not in _NONE_REASONS:
            none_reason = "unanswerable"
        reply = _str(data, "reply")[:600] or message(language, none_reason)

    plan = Plan(
        route=route,
        language=language,
        standalone_question=standalone,
        sql_question=sql_question,
        retrieval=retrieval,
        none_reason=none_reason,
        reply=reply,
    )
    return plan, warnings
