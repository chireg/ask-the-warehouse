"""Judge samples built from stored `eval_agent --log` JSONL files. No LLM, no settings."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from warehouse_agent.judge.prompts import context_ref

log = logging.getLogger(__name__)

ELIGIBLE_STATUSES = ("answered", "partial")


@dataclass(frozen=True)
class JudgeSample:
    id: str
    trace_id: str  # AgentResult.run_id == Langfuse trace id
    question: str  # plan.standalone_question or result.question
    answer: str
    contexts: list[str]
    refs: list[str]
    reference: str | None
    status: str
    route: str | None


def read_log(paths: Sequence[Path]) -> dict[str, dict]:
    """Case id -> last record, over all files in order. Warns on duplicate ids."""
    records: dict[str, dict] = {}
    for path in paths:
        with Path(path).open(encoding="utf-8") as f:
            for n, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    log.warning("%s:%d: not valid JSON, skipped", path, n)
                    continue
                case = rec.get("case") if isinstance(rec, dict) else None
                cid = case.get("id") if isinstance(case, dict) else None
                if not cid:
                    log.warning("%s:%d: record without case id, skipped", path, n)
                    continue
                if cid in records:
                    log.warning("duplicate case id %s (%s:%d): last record wins", cid, path, n)
                records[cid] = rec
    return records


def samples_from_log(
    paths: Sequence[Path], references: Mapping[str, str | None]
) -> tuple[list[JudgeSample], list[str]]:
    """Eligible samples sorted by case id, plus skip messages."""
    samples: list[JudgeSample] = []
    skipped: list[str] = []
    records = read_log(paths)
    for cid in sorted(records):
        result = records[cid].get("result")
        if not isinstance(result, dict):
            skipped.append(f"{cid}: skipped (no result, route-only record)")
            continue
        status = result.get("status") or ""
        answer = (result.get("answer") or "").strip()
        evidence = result.get("evidence") or []
        contexts = [e.get("text", "") for e in evidence if isinstance(e, dict)]
        refs = [
            e.get("ref") or context_ref(e.get("text", "")) or f"C{i}"
            for i, e in enumerate(evidence, start=1)
            if isinstance(e, dict)
        ]
        if status not in ELIGIBLE_STATUSES or not answer or not contexts:
            reason = f"status {status}, {len(contexts)} contexts"
            if not answer:
                reason += ", empty answer"
            skipped.append(f"{cid}: skipped ({reason})")
            continue
        plan = result.get("plan") or {}
        question = (plan.get("standalone_question") or "").strip() or result.get("question") or ""
        samples.append(
            JudgeSample(
                id=cid,
                trace_id=result.get("run_id") or "",
                question=question,
                answer=answer,
                contexts=contexts,
                refs=refs,
                reference=references.get(cid) or None,
                status=status,
                route=result.get("route"),
            )
        )
    return samples, skipped
