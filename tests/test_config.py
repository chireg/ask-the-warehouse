from pathlib import Path

import pytest
from pydantic import ValidationError

from warehouse_agent.config import PROJECT_ROOT, Settings


def make(**env) -> Settings:
    # _env_file=None: test the env-var parsing without reading the developer's .env
    return Settings(_env_file=None, **env)


def test_defaults_point_inside_project():
    s = make()
    assert s.raw_data_dir == PROJECT_ROOT / "data" / "raw"
    assert s.sql_max_rows == 200


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_MODEL", "some-other-model")
    monkeypatch.setenv("SQL_MAX_ROWS", "50")
    s = make()
    assert s.anthropic_model == "some-other-model"
    assert s.sql_max_rows == 50


def test_api_key_is_hidden_in_repr(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    s = make()
    assert "sk-ant-secret" not in repr(s)
    assert s.anthropic_api_key.get_secret_value() == "sk-ant-secret"


@pytest.mark.parametrize("bad", ["0", "-1", "100000"])
def test_row_limit_must_be_sane(monkeypatch, bad):
    monkeypatch.setenv("SQL_MAX_ROWS", bad)
    with pytest.raises(ValidationError):
        make()


def test_relative_paths_resolve_against_project_root():
    s = make()
    assert s.resolve(Path("data/x.duckdb")) == PROJECT_ROOT / "data" / "x.duckdb"
    assert s.resolve(Path("/abs/x")) == Path("/abs/x")


ANTHROPIC_VARS = [
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_FEDERATION_RULE_ID",
    "ANTHROPIC_ORGANIZATION_ID",
    "ANTHROPIC_IDENTITY_TOKEN_FILE",
    "ANTHROPIC_IDENTITY_TOKEN",
    "ANTHROPIC_WORKSPACE_ID",
    "ANTHROPIC_SERVICE_ACCOUNT_ID",
]


@pytest.fixture
def clean_anthropic_env(monkeypatch):
    for name in ANTHROPIC_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def set_federation(mp, **extra):
    mp.setenv("ANTHROPIC_FEDERATION_RULE_ID", "fdrl_test")
    mp.setenv("ANTHROPIC_ORGANIZATION_ID", "org-test")
    mp.setenv("ANTHROPIC_IDENTITY_TOKEN_FILE", "/tmp/token.jwt")
    for k, v in extra.items():
        mp.setenv(k, v)


def test_no_credentials(clean_anthropic_env):
    assert make().anthropic_auth_mode() is None


def test_federation_detected(clean_anthropic_env):
    set_federation(clean_anthropic_env)
    assert make().anthropic_auth_mode() == "federation"


def test_federation_needs_all_three(clean_anthropic_env):
    set_federation(clean_anthropic_env)
    clean_anthropic_env.delenv("ANTHROPIC_ORGANIZATION_ID")
    assert make().anthropic_auth_mode() is None


def test_api_key_outranks_federation(clean_anthropic_env):
    set_federation(clean_anthropic_env, ANTHROPIC_API_KEY="sk-ant-x")
    assert make().anthropic_auth_mode() == "api_key"


def test_blank_values_count_as_unset(clean_anthropic_env):
    set_federation(clean_anthropic_env, ANTHROPIC_API_KEY="")
    s = make()
    assert s.anthropic_api_key is None
    assert s.anthropic_auth_mode() == "federation"


def test_export_skips_blank_and_keeps_existing(clean_anthropic_env):
    import os

    set_federation(clean_anthropic_env)
    s = make()
    clean_anthropic_env.delenv("ANTHROPIC_FEDERATION_RULE_ID")
    clean_anthropic_env.setenv("ANTHROPIC_ORGANIZATION_ID", "org-from-shell")
    s.export_anthropic_env()
    assert os.environ["ANTHROPIC_FEDERATION_RULE_ID"] == "fdrl_test"
    assert os.environ["ANTHROPIC_ORGANIZATION_ID"] == "org-from-shell"
    assert "ANTHROPIC_API_KEY" not in os.environ


def test_llm_provider_defaults_to_gemini():
    s = make()
    assert s.llm_provider == "gemini"
    assert s.gemini_api_key is None


def test_llm_provider_rejects_unknown(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValidationError):
        make()


def test_gemini_key_is_hidden_in_repr(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    assert "gemini-secret" not in repr(make())


def test_retrieval_defaults():
    s = make()
    assert s.retrieval_mode == "vector"
    assert s.rrf_k == 60
    assert s.reranker_model == "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def test_retrieval_mode_rejects_unknown(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MODE", "foo")
    with pytest.raises(ValidationError):
        make()


def test_sql_and_llm_defaults():
    s = make()
    assert s.sql_max_repairs == 1
    assert s.sql_knowledge == "retriever"
    assert s.sql_context_chunks == 4
    assert s.sql_memory_limit == "2GB"
    assert s.llm_max_retries == 3
    assert s.gemini_thinking_level == "low"
    assert s.anthropic_effort == "low"
    assert s.anthropic_fallbacks is True


@pytest.mark.parametrize(
    ("name", "value"),
    [("SQL_KNOWLEDGE", "foo"), ("SQL_MAX_REPAIRS", "9"), ("ANTHROPIC_EFFORT", "none")],
)
def test_bad_sql_and_llm_values_rejected(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        make()


def test_gemini_thinking_level_accepts_high(monkeypatch):
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "high")
    assert make().gemini_thinking_level == "high"


def test_agent_defaults():
    s = Settings(_env_file=None)
    assert s.agent_max_llm_calls == 4
    assert s.agent_review_k == 8
    assert s.agent_knowledge_k == 3
    assert s.agent_sql_preview_rows == 20
    assert s.agent_max_cell_chars == 80
    assert s.agent_review_max_chars == 300
    assert s.agent_knowledge_max_chars == 800
    assert s.agent_max_evidence_chars == 12000
    assert s.agent_history_turns == 3
    assert s.agent_max_question_chars == 1000
    assert s.agent_plan_max_tokens == 1024
    assert s.agent_answer_max_tokens == 2048


@pytest.mark.parametrize("kw", [{"agent_max_llm_calls": 0}, {"agent_review_k": 21}])
def test_agent_bounds(kw):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **kw)


def test_phase6_defaults():
    s = make()
    assert s.tracing == "none"
    assert s.agent_warmup is True
    assert s.llm_retry_429_base_seconds == 2.0
    assert s.llm_retry_5xx_base_seconds == 0.5
    assert s.llm_retry_timeouts is False
    assert s.langfuse_environment == "development"
    assert s.langfuse_timeout_seconds == 3
    assert s.langfuse_flush_interval_seconds == 2.0
    assert s.langfuse_shutdown_timeout_seconds == 5.0
    assert s.langfuse_probe_timeout_seconds == 0.5
    assert s.langfuse_sample_rate == 1.0
    assert s.tracing_capture_content is True
    assert s.tracing_max_field_chars == 20_000
    assert s.eval_judge_model == "gemma-4-31b-it"
    assert s.eval_judge_thinking_level is None
    assert s.eval_judge_compat is True
    assert s.eval_judge_max_tokens == 4096
    assert s.eval_judge_timeout_seconds == 180.0
    assert s.eval_judge_max_calls == 40
    assert s.eval_judge_delay_seconds == 4.0
    assert s.eval_judge_questions == 3
    assert s.eval_judge_max_claims == 12
    assert s.eval_judge_cache_dir == PROJECT_ROOT / ".cache" / "judge"
    assert s.eval_runs_dir == PROJECT_ROOT / "eval" / "runs"


@pytest.mark.parametrize("bad", ["langfuse-x", "Prod", "UPPER", ""])
def test_langfuse_environment_rejects_bad_values(bad):
    with pytest.raises(ValidationError):
        make(langfuse_environment=bad)


def test_sample_rate_bounds():
    with pytest.raises(ValidationError):
        make(langfuse_sample_rate=1.5)


def test_judge_bounds():
    with pytest.raises(ValidationError):
        make(eval_judge_questions=0)
    with pytest.raises(ValidationError):
        make(eval_judge_max_claims=41)


# Settings that predate the "documented in .env.example" rule.
_UNDOCUMENTED_LEGACY = {
    "anthropic_api_key",  # deliberately omitted: an API key outranks WIF
    "embedding_batch_size",
    "knowledge_dir",
    "raw_data_dir",
}


def test_env_example_documents_all_settings():
    import re

    text = (PROJECT_ROOT / ".env.example").read_text()
    names = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]*)=", text, flags=re.M))
    missing = {
        f.upper() for f in Settings.model_fields if f not in _UNDOCUMENTED_LEGACY
    } - names
    assert not missing, f"undocumented in .env.example: {sorted(missing)}"
    assert {"TRACING", "AGENT_WARMUP", "LLM_RETRY_5XX_BASE_SECONDS"} <= names
