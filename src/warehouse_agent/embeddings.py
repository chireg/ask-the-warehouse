"""Local text embeddings with sentence-transformers.

The model runs on this machine (Apple GPU through MPS when available, otherwise CPU), so
embedding costs nothing per call. The first use downloads the model from Hugging Face
into ~/.cache/huggingface; later runs work offline.

E5 models (intfloat/*e5*) were trained with a "query: " prefix on questions and a
"passage: " prefix on documents, and retrieve noticeably worse without them. The prefixes
are applied here so callers never have to remember.
"""

from collections.abc import Sequence
from functools import cached_property

import numpy as np


def prefixes_for(model_name: str) -> tuple[str, str]:
    """(query prefix, passage prefix) the model expects."""
    if "e5" in model_name.lower().rsplit("/", 1)[-1]:
        return "query: ", "passage: "
    return "", ""


def pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Embedder:
    def __init__(self, model_name: str, batch_size: int = 64, device: str | None = None):
        self.model_name = model_name
        self.batch_size = batch_size
        self._device = device
        self.query_prefix, self.passage_prefix = prefixes_for(model_name)

    @cached_property
    def model(self):
        # Imported here: loading torch takes seconds and most callers only need the class.
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name, device=self._device or pick_device())

    @property
    def dim(self) -> int:
        return self.model.get_embedding_dimension()

    def _encode(self, texts: Sequence[str], show_progress: bool) -> np.ndarray:
        # Normalised vectors: cosine similarity then equals the inner product.
        return self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )

    def embed_passages(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        return self._encode([self.passage_prefix + t for t in texts], show_progress)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.query_prefix + text], show_progress=False)[0]
