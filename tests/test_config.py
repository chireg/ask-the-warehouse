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
