"""Types shared by every retriever: the search filters and the hit they return.

`Filters` is the one place that knows what a filter means. It renders to SQL for
pgvector and also evaluates in Python for BM25, so both paths select the same rows.
"""

from dataclasses import asdict, dataclass
from datetime import date
from typing import Literal

from psycopg.types.json import Jsonb

Mode = Literal["vector", "bm25", "hybrid"]
SOURCES = ("review", "knowledge")


@dataclass(frozen=True)
class Filters:
    source: Literal["review", "knowledge"] | None = None
    min_score: int | None = None  # review_score >= (1..5)
    max_score: int | None = None  # review_score <= (1..5)
    category: str | None = None  # English category name; matches if in metadata.categories
    customer_state: str | None = None  # 2-letter code, upper-cased
    date_from: date | None = None  # review_date >= (inclusive)
    date_to: date | None = None  # review_date <= (inclusive)

    def __post_init__(self) -> None:
        # The agent passes JSON, so dates may arrive as "YYYY-MM-DD" strings.
        for name in ("date_from", "date_to"):
            value = getattr(self, name)
            if isinstance(value, str):
                object.__setattr__(self, name, date.fromisoformat(value))
        if self.source is not None and self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {self.source!r}")
        for name in ("min_score", "max_score"):
            value = getattr(self, name)
            if value is not None and not 1 <= value <= 5:
                raise ValueError(f"{name} must be between 1 and 5, got {value}")
        if (
            self.min_score is not None
            and self.max_score is not None
            and self.min_score > self.max_score
        ):
            raise ValueError("min_score is greater than max_score")
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from is after date_to")
        if self.customer_state is not None:
            state = self.customer_state.strip().upper()
            if len(state) != 2 or not state.isalpha():
                raise ValueError(f"customer_state must be 2 letters, got {self.customer_state!r}")
            object.__setattr__(self, "customer_state", state)
        if self.source == "knowledge" and self.has_review_filters:
            raise ValueError("review filters cannot be combined with source='knowledge'")

    @property
    def has_review_filters(self) -> bool:
        return any(
            v is not None
            for v in (
                self.min_score,
                self.max_score,
                self.category,
                self.customer_state,
                self.date_from,
                self.date_to,
            )
        )

    @property
    def sources(self) -> tuple[str, ...]:
        """Sources a search must cover: review filters only make sense for reviews."""
        if self.source:
            return (self.source,)
        if self.has_review_filters:
            return ("review",)
        return SOURCES

    def to_sql(self) -> tuple[str, list]:
        """A WHERE fragment with %s placeholders, and its params."""
        clauses: list[str] = []
        params: list = []
        if len(self.sources) == 1:
            clauses.append("source = %s")
            params.append(self.sources[0])
        if self.min_score is not None:
            clauses.append("(metadata->>'review_score')::int >= %s")
            params.append(self.min_score)
        if self.max_score is not None:
            clauses.append("(metadata->>'review_score')::int <= %s")
            params.append(self.max_score)
        # `@>` (not ->>) so the GIN index on metadata can be used.
        if self.category is not None:
            clauses.append("metadata @> %s")
            params.append(Jsonb({"categories": [self.category]}))
        if self.customer_state is not None:
            clauses.append("metadata @> %s")
            params.append(Jsonb({"customer_state": self.customer_state}))
        if self.date_from is not None:
            clauses.append("metadata->>'review_date' >= %s")
            params.append(self.date_from.isoformat())
        if self.date_to is not None:
            clauses.append("metadata->>'review_date' <= %s")
            params.append(self.date_to.isoformat())
        return (" AND ".join(clauses) or "TRUE"), params

    def matches(self, source: str, metadata: dict) -> bool:
        """Same semantics as `to_sql`, for retrievers that filter in Python (BM25)."""
        if source not in self.sources:
            return False
        metadata = metadata or {}
        if self.min_score is not None or self.max_score is not None:
            score = metadata.get("review_score")
            if score is None:
                return False
            if self.min_score is not None and score < self.min_score:
                return False
            if self.max_score is not None and score > self.max_score:
                return False
        if self.category is not None and self.category not in (metadata.get("categories") or []):
            return False
        if self.customer_state is not None and metadata.get("customer_state") != self.customer_state:
            return False
        if self.date_from is not None or self.date_to is not None:
            when = metadata.get("review_date")
            if when is None:
                return False
            if self.date_from is not None and when < self.date_from.isoformat():
                return False
            if self.date_to is not None and when > self.date_to.isoformat():
                return False
        return True


@dataclass(slots=True)
class Hit:
    id: int
    source: str
    source_id: str
    chunk_index: int
    content: str
    metadata: dict
    score: float = 0.0  # final: rerank_score if reranked, else rrf_score
    vector_rank: int | None = None  # 1-based rank in the vector list
    vector_score: float | None = None  # cosine similarity = 1 - distance
    bm25_rank: int | None = None  # 1-based rank in its per-source BM25 list
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    def citation(self) -> str:
        """Stable reference the answer can cite."""
        if self.source == "review":
            return f"review:{self.source_id}"
        return f"knowledge:{self.metadata['file']}#{self.metadata['section']}"

    def to_dict(self) -> dict:
        return {**asdict(self), "citation": self.citation()}
