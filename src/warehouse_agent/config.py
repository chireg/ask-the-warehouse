"""Central configuration.

Every setting comes from an environment variable (or the .env file), so the code never
hard-codes a model name, key or connection string. Import `get_settings()` wherever you
need config; it is cached, so the .env file is read once per process.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env also holds docker-compose-only values
        env_ignore_empty=True,  # a blank `KEY=` line means "not set", not ""
    )

    # LLM provider. "gemini" uses Google's free API tier (rate-limited; free-tier prompts
    # may be used by Google to improve its products). "anthropic" is paid per token.
    llm_provider: Literal["gemini", "anthropic"] = "gemini"

    # Gemini: API key from Google AI Studio.
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"

    # Anthropic. Auth is Workload Identity Federation (WIF); an API key also works.
    anthropic_model: str = "claude-opus-5-5"
    anthropic_api_key: SecretStr | None = None
    anthropic_federation_rule_id: str | None = None
    anthropic_organization_id: str | None = None
    anthropic_identity_token_file: Path | None = None
    anthropic_identity_token: SecretStr | None = None
    anthropic_workspace_id: str | None = None
    anthropic_service_account_id: str | None = None
    # Anthropic effort level; Opus 5.5 always thinks, effort sets how much.
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    # Server-side fallback to another model if a request is refused.
    anthropic_fallbacks: bool = True

    # Gemini thinking depth; lower is faster and uses less free-tier quota.
    gemini_thinking_level: Literal["minimal", "low", "medium", "high"] | None = "low"
    # Comma-separated models tried at once, with no wait, when the main model returns 429 or
    # 5xx. Each has its own free-tier quota. Empty = retry the main model only.
    gemini_fallback_models: str = "gemini-3.1-flash-lite"

    # LLM call settings shared by both providers.
    # Output token cap, including thinking tokens.
    llm_max_output_tokens: int = Field(default=4096, gt=0, le=65536)
    # Per-request timeout.
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    # Retries on rate limits (429) and server errors.
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    # A suggested wait longer than this (usually a used-up daily quota) fails at once.
    llm_max_backoff_seconds: float = Field(default=60.0, gt=0)
    # Retry backoff bases (Phase 6): 429 rate limits and 5xx server errors.
    llm_retry_429_base_seconds: float = Field(default=2.0, gt=0, le=60)
    llm_retry_5xx_base_seconds: float = Field(default=0.5, gt=0, le=60)
    # Also retry request timeouts (off by default: a timeout may already have cost quota).
    llm_retry_timeouts: bool = False
    # Backup request: if an agent call has no answer after this many seconds, send the same
    # request to the first fallback model and keep the first answer. 0 = off. Costs 1 extra
    # request, from the free quota, only for slow calls.
    # 2 s to the main model measured best (p7-hedge2s: p95 3.9 s against 18.7 s with both off).
    llm_hedge_after_seconds: float = Field(default=2.0, ge=0, le=60)
    # Send the backup request to the main model instead of the first fallback model.
    llm_hedge_same_model: bool = True

    # Embeddings. The vector column is sized from embedding_dim, so changing the model
    # means changing the dimension too and re-running ingestion.
    embedding_model: str = "intfloat/multilingual-e5-base"
    embedding_dim: int = Field(default=768, gt=0)
    embedding_batch_size: int = Field(default=64, gt=0)

    # Retrieval. Candidate lists are cut to retrieval_candidates per retriever before
    # fusion; the reranker then rescores the top rerank_top_n fused hits.
    retrieval_mode: Literal["vector", "bm25", "hybrid"] = "vector"
    retrieval_candidates: int = Field(default=50, gt=0, le=500)
    rrf_k: int = Field(default=60, gt=0)
    vector_ef_search: int = Field(default=100, gt=0, le=1000)
    rerank_enabled: bool = True
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    rerank_top_n: int = Field(default=50, gt=0, le=500)
    reranker_max_length: int = Field(default=512, gt=0)
    reranker_batch_size: int = Field(default=32, gt=0)

    # Storage
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    knowledge_dir: Path = PROJECT_ROOT / "docs" / "knowledge"
    duckdb_path: Path = PROJECT_ROOT / "data" / "warehouse.duckdb"
    pg_dsn: str = "postgresql://warehouse:warehouse@localhost:5432/warehouse"

    # SQL guardrails
    sql_max_rows: int = Field(default=200, gt=0, le=10_000)
    sql_timeout_seconds: float = Field(default=10.0, gt=0)
    # Extra LLM calls allowed to repair a query that failed validation or execution.
    sql_max_repairs: int = Field(default=1, ge=0, le=3)
    # Where SQL generation gets knowledge-doc context: retriever (pgvector), all chunks, or pinned rules only.
    sql_knowledge: Literal["retriever", "all", "pinned"] = "retriever"
    # Knowledge chunks fetched per question when sql_knowledge is "retriever".
    sql_context_chunks: int = Field(default=4, ge=0, le=10)
    # DuckDB memory cap for the sandboxed connection.
    sql_memory_limit: str = "2GB"

    # Agent (Phase 4)
    # Hard cap on LLM calls per question, SQL tool included.
    agent_max_llm_calls: int = Field(default=4, ge=1, le=10)
    agent_review_k: int = Field(default=8, ge=1, le=20)
    agent_knowledge_k: int = Field(default=3, ge=0, le=10)
    agent_sql_preview_rows: int = Field(default=20, ge=1, le=200)
    agent_max_cell_chars: int = Field(default=80, ge=10, le=1000)
    agent_review_max_chars: int = Field(default=300, ge=50, le=2000)
    agent_knowledge_max_chars: int = Field(default=800, ge=100, le=5000)
    agent_max_evidence_chars: int = Field(default=12000, ge=1000, le=100_000)
    agent_history_turns: int = Field(default=3, ge=0, le=10)
    agent_max_question_chars: int = Field(default=1000, ge=50, le=10_000)
    # Output caps, including thinking tokens.
    agent_plan_max_tokens: int = Field(default=1024, gt=0, le=65536)
    agent_answer_max_tokens: int = Field(default=2048, gt=0, le=65536)
    # Pre-load embedder and reranker at API start-up and in scripts (0 LLM calls).
    agent_warmup: bool = True

    # Browser chat client
    api_base_url: str = "http://127.0.0.1:8000"
    api_timeout_seconds: float = Field(default=300.0, gt=0)
    # Chat shows money in USD: BRL amounts times this fixed rate (display only).
    usd_per_brl: float = Field(default=0.18, gt=0)
    # Chat translates cited Portuguese reviews to English (display only; 1 call per answer).
    translate_reviews: bool = True
    # flash-lite answers in about 1-2 s; Gemma took 45-90 s per batch on the free API.
    translate_model: str = "gemini-3.5-flash-lite"
    translate_thinking_level: Literal["minimal", "low", "medium", "high"] | None = "minimal"
    translate_compat: bool = False
    translate_max_tokens: int = Field(default=2048, gt=0, le=65536)
    translate_timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    translate_max_items: int = Field(default=12, ge=1, le=50)
    translate_max_chars: int = Field(default=2000, ge=100, le=20000)
    translate_cache_dir: Path | None = PROJECT_ROOT / ".cache" / "translate"
    # Start translating cited reviews in the background as soon as /ask answers.
    translate_prefetch: bool = True

    # Observability
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    # Tracing (Phase 6). Never blocks or breaks answers.
    tracing: Literal["none", "langfuse"] = "none"
    langfuse_environment: str = Field(default="development", pattern=r"^[a-z0-9_-]{1,40}$")
    langfuse_timeout_seconds: int = Field(default=3, ge=1, le=30)
    langfuse_flush_interval_seconds: float = Field(default=2.0, gt=0, le=60)
    langfuse_shutdown_timeout_seconds: float = Field(default=5.0, ge=0, le=60)
    # Start-up reachability probe; 0 = no probe.
    langfuse_probe_timeout_seconds: float = Field(default=0.5, ge=0, le=10)
    langfuse_sample_rate: float = Field(default=1.0, ge=0, le=1)
    tracing_capture_content: bool = True
    tracing_max_field_chars: int = Field(default=20_000, ge=200, le=1_000_000)

    # RAGAS-style judge (Phase 6). Default is Gemma 4 31B via the Gemini API key.
    eval_judge_model: str = "gemma-4-31b-it"
    # Gemma accepts no thinking config, so the default is None.
    eval_judge_thinking_level: Literal["minimal", "low", "medium", "high"] | None = None
    # Gemma mode: system prompt inlined, no response_schema, JSON parsed from text.
    eval_judge_compat: bool = True
    eval_judge_max_tokens: int = Field(default=4096, gt=0, le=65536)  # 2048 truncated JSON on 9 contexts
    # Gemma judge calls on long evidence can exceed 60 s; the Gemini SDK sends this as the
    # server deadline, so a short value returns 504 "Deadline expired".
    eval_judge_timeout_seconds: float = Field(default=180.0, gt=0, le=600)
    eval_judge_max_calls: int = Field(default=40, ge=1, le=1000)
    eval_judge_delay_seconds: float = Field(default=4.0, ge=0, le=120)
    eval_judge_questions: int = Field(default=3, ge=1, le=5)
    eval_judge_max_claims: int = Field(default=12, ge=1, le=40)
    eval_judge_cache_dir: Path = PROJECT_ROOT / ".cache" / "judge"
    eval_runs_dir: Path = PROJECT_ROOT / "eval" / "runs"

    @field_validator("langfuse_environment")
    @classmethod
    def _env_not_langfuse_prefixed(cls, v: str) -> str:
        # Langfuse reserves the "langfuse" prefix; the Rust regex engine has no lookahead.
        if v.startswith("langfuse"):
            raise ValueError("langfuse_environment must not start with 'langfuse'")
        return v

    def anthropic_auth_mode(self) -> str | None:
        """Which credential the Anthropic SDK will pick: "api_key", "federation" or None.

        Mirrors the SDK's precedence: an API key outranks WIF. WIF needs the rule id,
        the organization id and an identity token (file or raw value).
        """
        if self.anthropic_api_key and self.anthropic_api_key.get_secret_value():
            return "api_key"
        has_token = bool(self.anthropic_identity_token_file) or bool(
            self.anthropic_identity_token and self.anthropic_identity_token.get_secret_value()
        )
        if self.anthropic_federation_rule_id and self.anthropic_organization_id and has_token:
            return "federation"
        return None

    def export_anthropic_env(self) -> None:
        """Copy the Anthropic auth values from .env into os.environ.

        pydantic-settings reads .env into this object only; the Anthropic SDK reads
        credentials from the process environment. Call this before creating the client.
        Empty values are skipped, and values already in the environment win.
        """
        values = {
            "ANTHROPIC_API_KEY": self.anthropic_api_key,
            "ANTHROPIC_FEDERATION_RULE_ID": self.anthropic_federation_rule_id,
            "ANTHROPIC_ORGANIZATION_ID": self.anthropic_organization_id,
            "ANTHROPIC_IDENTITY_TOKEN_FILE": self.anthropic_identity_token_file,
            "ANTHROPIC_IDENTITY_TOKEN": self.anthropic_identity_token,
            "ANTHROPIC_WORKSPACE_ID": self.anthropic_workspace_id,
            "ANTHROPIC_SERVICE_ACCOUNT_ID": self.anthropic_service_account_id,
        }
        for name, value in values.items():
            if isinstance(value, SecretStr):
                value = value.get_secret_value()
            if name == "ANTHROPIC_IDENTITY_TOKEN_FILE" and value:
                value = str(self.resolve(Path(value)))
            if value:
                os.environ.setdefault(name, str(value))

    def resolve(self, path: Path) -> Path:
        """Make a relative path from .env relative to the project root, not the cwd."""
        return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache
def get_settings() -> Settings:
    return Settings()
