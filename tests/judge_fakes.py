"""Fakes for the judge tests: embedder, sample factory and judge JSON helpers."""

from __future__ import annotations

import numpy as np

from warehouse_agent.judge.samples import JudgeSample


class FakeEmbedder:
    def __init__(self, mapping: dict[str, np.ndarray] | None = None, default=None):
        self.mapping = mapping or {}
        self.default = np.array([1.0, 0.0]) if default is None else np.asarray(default)
        self.calls: list[str] = []

    def embed_query(self, text: str) -> np.ndarray:
        self.calls.append(text)
        return np.asarray(self.mapping.get(text, self.default), dtype=float)


def make_sample(
    id="a01",
    *,
    question="What is the late rate?",
    answer="The rate is 6.77% [S1].",
    contexts=("[S1] sql result", "[R1] review one", "[R2] review two"),
    refs=("S1", "R1", "R2"),
    reference="The rate is 6.77%. It is a ratio.",
    status="answered",
    route="both",
    trace_id=None,
) -> JudgeSample:
    return JudgeSample(
        id=id, trace_id=trace_id or f"t-{id}", question=question, answer=answer,
        contexts=list(contexts), refs=list(refs), reference=reference, status=status, route=route,
    )  # fmt: skip


def answer_json(claims=(True,), questions=("q1", "q2", "q3"), noncommittal=False) -> dict:
    return {
        "claims": [{"claim": f"c{i}", "supported": bool(v)} for i, v in enumerate(claims)],
        "questions": list(questions),
        "noncommittal": noncommittal,
    }


def context_json(verdicts, ref_claims=()) -> dict:
    return {
        "contexts": [{"ref": r, "useful": bool(u)} for r, u in verdicts],
        "reference_claims": [
            {"claim": f"r{i}", "attributed": bool(v)} for i, v in enumerate(ref_claims)
        ],
    }
