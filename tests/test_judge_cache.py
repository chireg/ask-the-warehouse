import logging

from warehouse_agent.judge import prompts
from warehouse_agent.judge.cache import JudgeCache

REC = {"data": {"a": 1}, "model": "m", "input_tokens": 1, "output_tokens": 2, "created": "t"}


def test_roundtrip(tmp_path):
    c = JudgeCache(tmp_path / "cache")
    k = JudgeCache.key("m", "v", "s", "p", {})
    assert c.get(k) is None
    c.put(k, REC)
    assert c.get(k) == REC
    assert (tmp_path / "cache" / k[:2] / f"{k}.json").exists()


def test_key_stability_and_sensitivity(monkeypatch):
    k = JudgeCache.key("m", "v", "s", "p", {"x": 1})
    assert k == JudgeCache.key("m", "v", "s", "p", {"x": 1})
    assert k != JudgeCache.key("m", "v", "s", "p2", {"x": 1})
    assert k != JudgeCache.key("m2", "v", "s", "p", {"x": 1})
    assert k != JudgeCache.key("m", prompts.PROMPT_VERSION, "s", "p", {"x": 1})
    monkeypatch.setattr(prompts, "PROMPT_VERSION", "other")
    assert JudgeCache.key("m", "v", "s", "p", {}) != JudgeCache.key(
        "m", prompts.PROMPT_VERSION, "s", "p", {}
    )


def test_disabled(tmp_path):
    c = JudgeCache(None)
    assert c.get("abcd") is None
    c.put("abcd", REC)
    assert list(tmp_path.iterdir()) == []


def test_corrupt_file(tmp_path, caplog):
    c = JudgeCache(tmp_path)
    k = "ab" + "0" * 62
    (tmp_path / "ab").mkdir()
    (tmp_path / "ab" / f"{k}.json").write_text("{not json")
    with caplog.at_level(logging.WARNING):
        assert c.get(k) is None
    assert "unreadable" in caplog.text


def test_no_tmp_left(tmp_path):
    c = JudgeCache(tmp_path)
    c.put("cd" + "1" * 62, REC)
    assert not list(tmp_path.rglob("*.tmp"))
