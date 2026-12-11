"""Golden-set loading and scoring for the agent eval.

Pure and offline: no LLM, no network. `score_case` grades one `AgentResult` against one
case from `eval/agent_golden.jsonl`; `summarize` aggregates the per-case scores.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Literal, get_args

from warehouse_agent.agent.citations import strip_refs
from warehouse_agent.agent.numbers import matches, parse_numbers
from warehouse_agent.agent.types import AgentResult, EvidenceKind, Route, Status

CASE_FIELDS = {
    "id", "question", "history", "routes", "statuses", "lang", "cite_kinds",
    "cite_contains", "numbers", "keywords", "forbid",
}  # fmt: skip
_OPTIONAL_FIELDS = {"max_calls", "reference"}

_ROUTES = set(get_args(Route))
_STATUSES = set(get_args(Status))
_KINDS = set(get_args(EvidenceKind))

_PT_WORDS = {
    "de", "que", "não", "os", "as", "para", "com", "uma", "dos", "das", "foram", "são", "é",
    "pedidos", "clientes", "entrega",
}  # fmt: skip
_EN_WORDS = {
    "the", "of", "and", "is", "are", "to", "what", "which", "orders", "customers", "was",
    "were", "delivery",
}  # fmt: skip
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def load_cases(path: Path) -> list[dict]:
    """Read and validate the golden file. Raises ValueError on any malformed case."""
    cases: list[dict] = []
    seen: set[str] = set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"line {n}: invalid JSON: {e}") from e
        if not isinstance(case, dict):
            raise ValueError(f"line {n}: case must be an object")
        missing = CASE_FIELDS - case.keys()
        if missing:
            raise ValueError(f"line {n}: missing fields {sorted(missing)}")
        extra = case.keys() - CASE_FIELDS - _OPTIONAL_FIELDS
        if extra:
            raise ValueError(f"line {n}: unknown fields {sorted(extra)}")
        cid = case["id"]
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"line {n}: id must be a non-empty string")
        if cid in seen:
            raise ValueError(f"line {n}: duplicate id {cid!r}")
        seen.add(cid)
        for key, allowed in (("routes", _ROUTES), ("statuses", _STATUSES), ("cite_kinds", _KINDS)):
            vals = case[key]
            if not isinstance(vals, list) or any(v not in allowed for v in vals):
                raise ValueError(f"{cid}: bad {key} {vals!r}; allowed {sorted(allowed)}")
        if not case["routes"] or not case["statuses"]:
            raise ValueError(f"{cid}: routes and statuses must be non-empty")
        if case["lang"] not in ("en", "pt"):
            raise ValueError(f"{cid}: lang must be en or pt")
        if not all(isinstance(g, list) and g for g in case["keywords"]):
            raise ValueError(f"{cid}: keywords must be a list of non-empty lists")
        if not all(isinstance(h, dict) and {"question", "answer"} <= h.keys() for h in case["history"]):
            raise ValueError(f"{cid}: history items need question and answer")
        if "reference" in case:
            ref = case["reference"]
            if not isinstance(ref, str) or not ref.strip() or len(ref) > 1000:
                raise ValueError(f"{cid}: reference must be a non-empty string of at most 1000 characters")
        cases.append(case)
    return cases


_QUOTED = re.compile(r'"[^"\n]*"|“[^”\n]*”|«[^»\n]*»')


def strip_quotes(text: str) -> str:
    """Remove quoted spans ("...", “...”, «...») so quoted reviews don't sway language detection."""
    return _QUOTED.sub(" ", text)


def detect_language(text: str) -> Literal["pt", "en", "unknown"]:
    words = [w.lower() for w in _WORD.findall(text)]
    pt = sum(w in _PT_WORDS for w in words)
    en = sum(w in _EN_WORDS for w in words)
    if pt > en and pt >= 2:
        return "pt"
    if en > pt and en >= 2:
        return "en"
    return "unknown"


def _token_in(token: str, text: str) -> bool:
    if len(token) <= 3:  # short codes like "AL" must not match inside "total"
        return re.search(rf"(?<!\w){re.escape(token)}(?!\w)", text) is not None
    return token.lower() in text.lower()


def keywords_ok(text: str, groups: list[list[str]]) -> bool:
    """Every group needs at least one matching alternative."""
    return all(any(_token_in(t, text) for t in g) for g in groups)


def score_route(case: dict, route: str | None) -> dict:
    routes = case["routes"]
    return {"route_ok": route in routes, "route_exact": route == routes[0]}


def _count(v: object) -> int:
    return len(v) if isinstance(v, (list, tuple, set)) else int(bool(v))


def score_case(case: dict, result: AgentResult) -> dict:
    answer = result.answer or ""
    plain = strip_refs(answer)
    route = score_route(case, result.route)
    status_ok = result.status in case["statuses"]

    cites = result.citations or []
    kinds = {c.get("kind") for c in cites}
    cite_strings = [str(c.get("citation", "")) for c in cites]
    cite_ok = all(k in kinds for k in case["cite_kinds"]) and all(
        any(sub in s for s in cite_strings) for sub in case["cite_contains"]
    )

    found = parse_numbers(plain, case["lang"])
    numbers_ok = all(any(matches(n, ref) for n in found) for ref in case["numbers"])
    kw_ok = keywords_ok(plain, case["keywords"])
    forbid_ok = not any(f in answer for f in case["forbid"])

    # Quoted review excerpts are in the review's language (usually Portuguese); judge the
    # answer's own language without them.
    detected = detect_language(strip_quotes(plain))
    language_ok = detected in (case["lang"], "unknown")
    max_calls = case.get("max_calls")
    calls_ok = max_calls is None or result.llm_calls <= max_calls

    checks = result.checks or {}
    score = {
        "id": case["id"],
        **route,
        "status_ok": status_ok,
        "cite_ok": cite_ok,
        "numbers_ok": numbers_ok,
        "keywords_ok": kw_ok,
        "forbid_ok": forbid_ok,
        "language_ok": language_ok,
        "calls_ok": calls_ok,
        "unknown_refs": _count(checks.get("unknown_refs")),
        "uncited": bool(checks.get("uncited")),
        "unsupported_numbers": _count(checks.get("unsupported_numbers")),
        "llm_calls": result.llm_calls,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "elapsed_s": result.elapsed_ms / 1000.0,
        "retry_reasons": [r for c in result.calls for r in c.retry_reasons],
        "retry_wait_ms": sum(c.retry_wait_ms for c in result.calls),
    }
    score["passed"] = all(
        score[k]
        for k in ("route_ok", "status_ok", "cite_ok", "numbers_ok", "keywords_ok",
                  "forbid_ok", "language_ok", "calls_ok")
    )  # fmt: skip
    return score


def _p95(xs: list[float]) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, -(-95 * len(s) // 100) - 1))]  # nearest rank


def summarize(scores: list[dict]) -> dict:
    n = len(scores)
    if not n:
        return {"n": 0}
    calls = [s["llm_calls"] for s in scores]
    lat = [s["elapsed_s"] for s in scores]
    by_reason = Counter(r for s in scores for r in s.get("retry_reasons", []))
    return {
        "n": n,
        "route_accuracy": sum(s["route_ok"] for s in scores) / n,
        "route_exact_accuracy": sum(s["route_exact"] for s in scores) / n,
        "pass_rate": sum(s["passed"] for s in scores) / n,
        "mean_calls": sum(calls) / n,
        "max_calls": max(calls),
        "total_input_tokens": sum(s["input_tokens"] for s in scores),
        "total_output_tokens": sum(s["output_tokens"] for s in scores),
        "unknown_refs_share": sum(s["unknown_refs"] > 0 for s in scores) / n,
        "uncited_share": sum(bool(s["uncited"]) for s in scores) / n,
        "latency_median_s": statistics.median(lat),
        "latency_p95_s": _p95(lat),
        "retries_by_reason": dict(by_reason),
        "retry_wait_s": sum(s.get("retry_wait_ms", 0.0) for s in scores) / 1000.0,
    }
