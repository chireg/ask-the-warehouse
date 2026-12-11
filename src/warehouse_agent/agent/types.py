"""Shared dataclasses for the agent. Stdlib and config only: no langgraph import."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

from warehouse_agent.config import Settings

Route = Literal["sql", "retrieval", "both", "none"]
NoneReason = Literal["off_topic", "unanswerable", "clarify"]
Status = Literal["answered", "partial", "unanswerable", "off_topic", "clarify", "error"]
EvidenceKind = Literal["sql", "review", "knowledge"]

_FILTER_FIELDS = ("min_score", "max_score", "category", "customer_state", "date_from", "date_to")


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str


@dataclass(frozen=True)
class RetrievalPlan:
    review_query: str = ""  # Portuguese search text; "" = no review search
    knowledge_query: str = ""  # English search text; "" = no doc search
    min_score: int | None = None
    max_score: int | None = None
    category: str | None = None
    customer_state: str | None = None
    date_from: str | None = None  # ISO date
    date_to: str | None = None
    bind_from_sql: Literal["category", "customer_state"] | None = None

    def review_filter_kwargs(self) -> dict:
        """Non-None filter fields only, for Filters(source="review", **kw)."""
        return {f: getattr(self, f) for f in _FILTER_FIELDS if getattr(self, f) is not None}

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Plan:
    route: Route
    language: str = "en"
    standalone_question: str = ""
    sql_question: str = ""
    retrieval: RetrievalPlan | None = None
    none_reason: NoneReason | None = None
    reply: str = ""

    @property
    def needs_sql(self) -> bool:
        return self.route in ("sql", "both")

    @property
    def needs_retrieval(self) -> bool:
        return self.route in ("retrieval", "both")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Evidence:
    ref: str  # "S1", "K2", "R3"
    kind: EvidenceKind
    citation: str  # "sql:<12 hex>", "knowledge:file#section", "review:rid:oid"
    text: str  # bounded block shown to the LLM
    data: dict = field(default_factory=dict)  # JSON-safe payload for UI

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LLMCall:
    node: str
    model: str
    ok: bool
    input_tokens: int | None = None
    output_tokens: int | None = None
    retries: int = 0
    retry_reasons: list[str] = field(default_factory=list)
    retry_wait_ms: float = 0.0
    ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AgentConfig:
    max_llm_calls: int = 4
    review_k: int = 8
    knowledge_k: int = 3
    review_rerank: bool = True
    sql_preview_rows: int = 20
    max_cell_chars: int = 80
    review_max_chars: int = 300
    knowledge_max_chars: int = 800
    max_evidence_chars: int = 12000
    history_turns: int = 3
    max_question_chars: int = 1000
    plan_max_tokens: int = 1024
    answer_max_tokens: int = 2048

    @classmethod
    def from_settings(cls, s: Settings) -> AgentConfig:
        return cls(
            max_llm_calls=s.agent_max_llm_calls,
            review_k=s.agent_review_k,
            knowledge_k=s.agent_knowledge_k,
            review_rerank=s.rerank_enabled,
            sql_preview_rows=s.agent_sql_preview_rows,
            max_cell_chars=s.agent_max_cell_chars,
            review_max_chars=s.agent_review_max_chars,
            knowledge_max_chars=s.agent_knowledge_max_chars,
            max_evidence_chars=s.agent_max_evidence_chars,
            history_turns=s.agent_history_turns,
            max_question_chars=s.agent_max_question_chars,
            plan_max_tokens=s.agent_plan_max_tokens,
            answer_max_tokens=s.agent_answer_max_tokens,
        )


@dataclass
class AgentResult:
    run_id: str
    question: str
    answer: str
    status: Status
    route: Route | None = None
    language: str | None = None
    citations: list[dict] = field(default_factory=list)  # [{"ref","kind","citation"}] in order of use
    evidence: list[Evidence] = field(default_factory=list)
    sql: dict | None = None  # SqlResult.to_dict() when SQL ran
    plan: dict | None = None
    checks: dict = field(default_factory=dict)  # {"unknown_refs","uncited","unsupported_numbers"}
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    llm_calls: int = 0
    llm_retries: int = 0
    llm_retry_wait_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    calls: list[LLMCall] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def contexts(self) -> list[str]:
        """Exactly the evidence texts the LLM saw (the RAGAS contexts)."""
        return [e.text for e in self.evidence]

    def to_dict(self) -> dict:
        """JSON-safe, assuming plan, sql and Evidence.data are JSON-safe."""
        return asdict(self)
