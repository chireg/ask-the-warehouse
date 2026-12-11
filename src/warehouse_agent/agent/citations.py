"""Citation checks: drop invented refs, report uncited answers and unsupported numbers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from warehouse_agent.agent.numbers import matches, parse_numbers
from warehouse_agent.agent.types import Evidence

REF_GROUP = re.compile(r"\[\s*([SRK]\d{1,3}(?:\s*[,;]\s*[SRK]\d{1,3})*)\s*\]")
_REF_REMOVE = re.compile(r"(?P<lead>[ \t]*)" + REF_GROUP.pattern.replace("(", "(?P<refs>", 1))
_YEARS = range(2000, 2031)


@dataclass
class CitationReport:
    text: str  # answer with unknown refs removed
    used: list[Evidence] = field(default_factory=list)  # cited, first-use order, unique
    unknown_refs: list[str] = field(default_factory=list)  # refs the model invented
    uncited: bool = False  # evidence existed but no valid ref was used
    unsupported_numbers: list[str] = field(default_factory=list)  # not traceable to SQL


def strip_refs(text: str) -> str:
    return REF_GROUP.sub("", text)


def _split(group: str) -> list[str]:
    return [r.strip() for r in re.split(r"[,;]", group)]


def _numeric(v: object) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return None
    return None


def _sql_numbers(evidence: list[Evidence]) -> list[float]:
    refs: list[float] = []
    for e in evidence:
        if e.kind != "sql":
            continue
        for row in e.data.get("rows") or []:
            for cell in row:
                x = _numeric(cell)
                if x is not None:
                    refs.append(x)
        rc = _numeric(e.data.get("row_count"))
        if rc is not None:
            refs.append(rc)
    return refs


def check_answer(
    answer: str, evidence: list[Evidence], *, question: str = "", language: str = "en"
) -> CitationReport:
    by_ref = {e.ref: e for e in evidence}
    used: list[Evidence] = []
    unknown: list[str] = []

    def repl(m: re.Match[str]) -> str:
        kept = []
        for r in _split(m.group("refs")):
            if r in by_ref:
                kept.append(r)
                if by_ref[r] not in used:
                    used.append(by_ref[r])
            elif r not in unknown:
                unknown.append(r)
        if kept:
            return m.group("lead") + "[" + ", ".join(kept) + "]"
        # Whole group gone: also drop the space before it when punctuation follows.
        nxt = m.string[m.end() : m.end() + 1]
        return "" if nxt in ("", ".", ",", ";", ":", "!", "?") else m.group("lead")

    text = _REF_REMOVE.sub(repl, answer)
    if unknown:
        text = re.sub(r"[ \t]{2,}", " ", text)

    q_values = [n.value for n in parse_numbers(question, language)]
    refs = _sql_numbers(evidence)
    unsupported: list[str] = []
    for n in parse_numbers(strip_refs(answer), language):
        if n.raw.isdigit() and (n.value <= 10 or int(n.value) in _YEARS):
            continue  # small integers and years are noise
        if any(abs(n.value - q) <= 1e-9 for q in q_values):
            continue
        if any(matches(n, r) for r in refs):
            continue
        if n.raw not in unsupported:
            unsupported.append(n.raw)

    return CitationReport(
        text=text,
        used=used,
        unknown_refs=unknown,
        uncited=bool(evidence) and not used,
        unsupported_numbers=unsupported,
    )
