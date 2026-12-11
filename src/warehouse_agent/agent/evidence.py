"""Turn tool outputs into bounded, citable Evidence blocks for the answer LLM.

Refs are short local ids (S1, K1.., R1..); citations are the global ids. SQL text is never
shown to the LLM, only the model's stated definition and a capped row preview.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from warehouse_agent.agent.types import AgentConfig, Evidence
from warehouse_agent.retrieval.types import Hit
from warehouse_agent.sql.tool import SqlResult

_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class EvidenceLimits:
    sql_rows: int = 20
    cell_chars: int = 80
    review_chars: int = 300
    knowledge_chars: int = 800
    total_chars: int = 12000

    @classmethod
    def from_config(cls, c: AgentConfig) -> EvidenceLimits:
        return cls(
            sql_rows=c.sql_preview_rows,
            cell_chars=c.max_cell_chars,
            review_chars=c.review_max_chars,
            knowledge_chars=c.knowledge_max_chars,
            total_chars=c.max_evidence_chars,
        )


def _truncate(s: str, max_chars: int) -> str:
    if len(s) <= max_chars:
        return s
    return s[: max(0, max_chars - 1)] + "…"


def format_value(v, max_chars: int) -> str:
    """Render a bounded cell while preserving the SQL value's numeric precision."""
    if v is None:
        return "NULL"
    if isinstance(v, bool):  # before float/int: bool is an int subclass
        return "true" if v else "false"
    s = str(v)
    # Newlines would break the one-row-per-line layout.
    return _truncate(_WS.sub(" ", s).strip(), max_chars)


def sql_evidence(result: SqlResult, limits: EvidenceLimits, ref: str = "S1") -> Evidence | None:
    if not result.ok:
        return None
    preview = [list(r) for r in result.rows[: limits.sql_rows]]
    lines = [
        f"[{ref}] SQL result",
        f"Definition: {result.notes or 'not stated'}",
        "Columns: " + " | ".join(result.columns),
    ]
    for row in preview:
        lines.append(" | ".join(format_value(v, limits.cell_chars) for v in row))
    footer = f"(showing {len(preview)} of {result.row_count} rows"
    if result.truncated:
        footer += f"; the query result was capped at {result.row_count} rows"
    lines.append(footer + ")")
    return Evidence(
        ref=ref,
        kind="sql",
        citation=result.citation() or "",
        text="\n".join(lines),
        data={
            "sql": result.sql,
            "columns": list(result.columns),
            "rows": preview,
            "row_count": result.row_count,
            "truncated": result.truncated,
            "notes": result.notes,
            "context_citations": list(result.context_citations),
        },
    )


def knowledge_evidence(hit: Hit, ref: str, limits: EvidenceLimits) -> Evidence:
    md = hit.metadata or {}
    file, section = md.get("file", ""), md.get("section", "")
    body = _truncate(hit.content.strip(), limits.knowledge_chars)
    return Evidence(
        ref=ref,
        kind="knowledge",
        citation=hit.citation(),
        text=f"[{ref}] {file} / {section}\n{body}",
        data={"file": file, "section": section},
    )


def review_evidence(hit: Hit, ref: str, limits: EvidenceLimits) -> Evidence:
    md = hit.metadata or {}
    cats = [str(c) for c in (md.get("categories") or [])]
    score = md.get("review_score")
    header = (
        f"[{ref}] review, score {score if score is not None else '?'}/5, "
        f"{md.get('review_date') or 'unknown date'}, "
        f"category {', '.join(cats[:2]) or 'unknown'}, "
        f"state {md.get('customer_state') or 'unknown'}"
    )
    body = _truncate(_WS.sub(" ", hit.content).strip(), limits.review_chars)
    return Evidence(
        ref=ref,
        kind="review",
        citation=hit.citation(),
        text=f"{header}\n{body}",
        data={
            "review_id": md.get("review_id"),
            "order_id": md.get("order_id"),
            "review_score": score,
            "review_date": md.get("review_date"),
            "categories": cats,
            "customer_state": md.get("customer_state"),
            "content": hit.content,
        },
    )


def build_evidence(
    sql: SqlResult | None,
    knowledge_hits: Sequence[Hit],
    review_hits: Sequence[Hit],
    limits: EvidenceLimits,
) -> tuple[list[Evidence], list[str]]:
    """Order S1, K1.., R1..; skip duplicate citations; drop from the end to fit total_chars."""
    items: list[Evidence] = []
    seen: set[str] = set()

    def add(ev: Evidence | None) -> None:
        if ev is not None and ev.citation not in seen:
            seen.add(ev.citation)
            items.append(ev)

    if sql is not None:
        add(sql_evidence(sql, limits, "S1"))
    # Refs count only kept items, so a skipped duplicate never leaves a gap before capping.
    k = 0
    for h in knowledge_hits:
        if h.citation() in seen:
            continue
        k += 1
        add(knowledge_evidence(h, f"K{k}", limits))
    r = 0
    for h in review_hits:
        if h.citation() in seen:
            continue
        r += 1
        add(review_evidence(h, f"R{r}", limits))

    warnings: list[str] = []
    dropped = 0
    while items and sum(len(e.text) for e in items) > limits.total_chars:
        if items[-1].kind == "sql":  # S1 is first: only the last item when it stands alone
            break
        items.pop()
        dropped += 1
    if dropped:
        warnings.append(f"evidence capped: dropped {dropped} items")
    return items, warnings


def render_evidence(items: Sequence[Evidence]) -> str:
    """Join the blocks; strip any literal closing tag so tool text cannot escape <evidence>."""
    return "\n\n".join(e.text.replace("</evidence>", "") for e in items)
