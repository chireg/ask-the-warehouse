"""Keyword search: an in-memory BM25 index per source, filtered in Python.

bm25s 0.3.17 smoke check (what the installed version actually does):
- `BM25().index(list[list[str]], show_progress=False)` accepts token lists directly.
- `retrieve([tokens], k=..., weight_mask=...)` returns a `Results(documents, scores)`
  namedtuple, both arrays of shape (n_queries, k). `documents` holds corpus row positions.
- A masked doc still comes back (score 0) when k exceeds the unmasked matches, so zero
  scores must be dropped. A query with no known token returns all zeros, not an error.
- `k` must not exceed the corpus size.

We tokenize ourselves (not `bm25s.tokenize`) so accents fold the same way for corpus and
query, and so the code does not depend on bm25s vocabulary internals.
"""

import re
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import replace
from functools import cache

import bm25s
import bm25s.stopwords as bm25s_stopwords
import numpy as np
import psycopg
import Stemmer

from warehouse_agent.retrieval.types import Filters, Hit

LANGUAGES = {"review": "portuguese", "knowledge": "english"}


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


@cache
def _stopwords(language: str) -> frozenset[str]:
    # STOPWORDS_EN has only 33 words (no "were"); EN_PLUS is the usable list.
    words = {
        "portuguese": bm25s_stopwords.STOPWORDS_PORTUGUESE,
        "english": bm25s_stopwords.STOPWORDS_EN_PLUS,
    }[language]
    return frozenset(strip_accents(w) for w in words)


@cache
def _stemmer(language: str) -> Stemmer.Stemmer:
    return Stemmer.Stemmer(language)


def tokenize(text: str, language: str) -> list[str]:
    tokens = re.findall(r"\w\w+", strip_accents(text.lower()))
    stop = _stopwords(language)
    kept = [t for t in tokens if t not in stop and not t.isdigit()]
    return _stemmer(language).stemWords(kept)


def fetch_rows(conn: psycopg.Connection, source: str, table: str = "documents") -> list[Hit]:
    """Load every row of a source without its vector, in id order."""
    if not table.replace("_", "").isalnum():
        raise ValueError(f"invalid table name: {table!r}")
    rows = conn.execute(
        f"SELECT id, source, source_id, chunk_index, content, metadata "
        f"FROM {table} WHERE source = %s ORDER BY id",
        (source,),
    ).fetchall()
    return [Hit(*row) for row in rows]


class BM25Index:
    def __init__(self, docs: list[Hit], language: str):
        self.docs = docs
        self.language = language
        corpus = [tokenize(d.content, language) for d in docs]
        self.vocab = {t for tokens in corpus for t in tokens}
        self.bm25: bm25s.BM25 | None = None
        if self.vocab:
            self.bm25 = bm25s.BM25()
            self.bm25.index(corpus, show_progress=False)

    def search(self, query: str, filters: Filters, limit: int) -> list[Hit]:
        if self.bm25 is None or limit <= 0:
            return []
        q_tokens = [t for t in tokenize(query, self.language) if t in self.vocab]
        if not q_tokens:
            return []
        mask = np.array(
            [filters.matches(d.source, d.metadata) for d in self.docs], dtype=np.float32
        )
        if not mask.any():
            return []
        res = self.bm25.retrieve(
            [q_tokens],
            k=min(limit, len(self.docs)),
            show_progress=False,
            n_threads=0,
            weight_mask=mask,
        )
        hits: list[Hit] = []
        for pos, score in zip(res.documents[0], res.scores[0], strict=True):
            if score <= 0:
                continue
            hits.append(
                replace(self.docs[int(pos)], bm25_rank=len(hits) + 1, bm25_score=float(score))
            )
        return hits


class BM25Searcher:
    """Builds one index per source on first use, so startup stays instant."""

    def __init__(self, load_rows: Callable[[str], list[Hit]]):
        self._load_rows = load_rows
        self._indexes: dict[str, BM25Index] = {}
        self._lock = threading.Lock()
        self.build_seconds: dict[str, float] = {}

    def _index(self, source: str) -> BM25Index:
        with self._lock:
            index = self._indexes.get(source)
            if index is None:
                start = time.perf_counter()
                index = BM25Index(self._load_rows(source), LANGUAGES[source])
                self.build_seconds[source] = time.perf_counter() - start
                self._indexes[source] = index
            return index

    def search(self, query: str, filters: Filters, limit: int) -> dict[str, list[Hit]]:
        return {s: self._index(s).search(query, filters, limit) for s in filters.sources}

    def refresh(self) -> None:
        """Drop cached indexes; call after re-ingestion."""
        with self._lock:
            self._indexes.clear()
