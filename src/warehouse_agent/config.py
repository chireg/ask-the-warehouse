"""Central configuration.

Every setting comes from an environment variable (or the .env file), so the code never
hard-codes a model name, key or connection string. Import `get_settings()` wherever you
need config; it is cached, so the .env file is read once per process.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env also holds docker-compose-only values
    )

    # LLM
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-sonnet-5-5"

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Storage
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    knowledge_dir: Path = PROJECT_ROOT / "docs" / "knowledge"
    duckdb_path: Path = PROJECT_ROOT / "data" / "warehouse.duckdb"
    pg_dsn: str = "postgresql://warehouse:warehouse@localhost:5432/warehouse"

    # SQL guardrails
    sql_max_rows: int = Field(default=200, gt=0, le=10_000)
    sql_timeout_seconds: float = Field(default=10.0, gt=0)

    # Observability
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None

    def resolve(self, path: Path) -> Path:
        """Make a relative path from .env relative to the project root, not the cwd."""
        return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache
def get_settings() -> Settings:
    return Settings()
