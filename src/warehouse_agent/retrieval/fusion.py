"""Reciprocal rank fusion: merge ranked lists without comparing their raw scores.

Cosine similarity and BM25 scores live on different scales, so fusing by score needs
tuning. RRF only uses ranks, which makes it safe to combine any retrievers.
"""

from collections.abc import Sequence
from dataclasses import replace

from warehouse_agent.retrieval.types import Hit

_STAGE_FIELDS = ("vector_rank", "vector_score", "bm25_rank", "bm25_score")


def rrf(lists: Sequence[Sequence[Hit]], k: int = 60) -> list[Hit]:
    """Fuse ranked hit lists. A hit scores 1/(k+rank) per list; scores add up by `Hit.id`.

    Returns copies (inputs are not mutated) sorted by fused score, best first. Ties keep
    first-seen order. Each copy carries the vector_*/bm25_* fields from any list that
    held it, and `rrf_score` and `score` are both set to the fused value.
    """
    merged: dict[int, Hit] = {}
    scores: dict[int, float] = {}
    for hits in lists:
        for rank, hit in enumerate(hits, start=1):
            scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (k + rank)
            if hit.id not in merged:
                merged[hit.id] = replace(hit)
                continue
            target = merged[hit.id]
            for name in _STAGE_FIELDS:
                value = getattr(hit, name)
                if value is not None and getattr(target, name) is None:
                    setattr(target, name, value)
    for hit_id, hit in merged.items():
        hit.rrf_score = hit.score = scores[hit_id]
    return sorted(merged.values(), key=lambda h: h.score, reverse=True)
