"""Pure RAGAS-style metric formulas. No LLM, no settings."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def faithfulness(supported: Sequence[bool]) -> float | None:
    """Share of claims supported by the contexts; None with no claims."""
    if not supported:
        return None
    return sum(1 for s in supported if s) / len(supported)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity; 0.0 if either vector is zero."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def answer_relevancy(
    question_vec: np.ndarray, generated_vecs: Sequence[np.ndarray], noncommittal: bool
) -> float | None:
    """Mean cosine of question vs generated questions; 0.0 if noncommittal."""
    if not generated_vecs:
        return None
    if noncommittal:
        return 0.0
    return float(np.mean([cosine(question_vec, v) for v in generated_vecs]))


def context_precision(useful: Sequence[bool]) -> float | None:
    """RAGAS average precision over ranked usefulness verdicts."""
    if not useful:
        return None
    hits = 0
    total = 0.0
    for k, v in enumerate(useful, start=1):
        if v:
            hits += 1
            total += hits / k
    return total / (hits + 1e-10)


def context_recall(attributed: Sequence[bool]) -> float | None:
    """Share of reference claims attributed to the contexts; None if empty."""
    if not attributed:
        return None
    return sum(1 for a in attributed if a) / len(attributed)


def mean_or_none(xs: Iterable[float | None]) -> float | None:
    vals = [x for x in xs if x is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)
