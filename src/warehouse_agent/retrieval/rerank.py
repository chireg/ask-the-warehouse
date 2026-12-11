"""Cross-encoder reranking.

A bi-encoder (the embedder) scores query and passage separately; a cross-encoder reads
them together, which is slower but much more precise. It is run only on the few dozen
candidates that fusion already surfaced. The model runs locally, so it costs nothing per
call; the first use downloads it from Hugging Face and later runs work offline.
"""

from collections.abc import Sequence
from functools import cached_property
from typing import Protocol

from warehouse_agent.embeddings import pick_device


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One relevance score per passage, in input order; higher is more relevant."""
        ...


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        max_length: int = 512,
        batch_size: int = 32,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self._device = device

    @cached_property
    def model(self):
        # Imported here: loading torch takes seconds and most callers only need the class.
        from sentence_transformers import CrossEncoder

        return CrossEncoder(
            self.model_name, max_length=self.max_length, device=self._device or pick_device()
        )

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        scores = self.model.predict(
            [(query, p) for p in passages],
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return scores.astype(float).tolist()
