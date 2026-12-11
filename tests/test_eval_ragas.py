"""scripts/eval_ragas.py with fakes only: no network, no Langfuse, no models, no real LLM."""

import importlib.util
import json
from pathlib import Path

import pytest
from judge_fakes import FakeEmbedder, answer_json, context_json
from pydantic import SecretStr

from warehouse_agent import embeddings as emb_mod
from warehouse_agent import llm as llm_mod
from warehouse_agent.config import Settings
from warehouse_agent.judge.cache import JudgeCache
from warehouse_agent.judge.runner import METRICS, RagasJudge
from warehouse_agent.judge.samples import samples_from_log
from warehouse_agent.llm import FakeLLM, LLMError

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "eval_ragas.py"
_spec = importlib.util.spec_from_file_location("eval_ragas_script", SCRIPT)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def _trace(i: int) -> str:
    return f"{i:032x}"


def record(cid, *, status="answered", answer="The rate is 6.77% [S1].", run=None, n_ctx=3):
    evidence = [
        {"text": f"[{'S' if k == 0 else 'R'}{k or 1}] text {k}", "ref": ("S1" if k == 0 else f"R{k}")}
        for k in range(n_ctx)
    ]
    return {
        "case": {"id": cid, "question": f"question {cid}"},
        "score": {"passed": True},
        "result": {
            "question": f"question {cid}",
            "status": status,
            "answer": answer,
            "route": "both",
            "run_id": run or _trace(int(cid[1:] or 0)),
            "evidence": evidence,
            "plan": {"standalone_question": f"standalone {cid}"},
        },
    }


def write_log(path: Path, records) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def log_two(tmp_path):
    """a01 and a02 eligible, a03 ineligible (off topic)."""
    return write_log(
        tmp_path / "run.jsonl",
        [record("a01"), record("a02"), record("a03", status="off_topic", answer="", n_ctx=0)],
    )


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        gemini_api_key=None,
        eval_judge_cache_dir=tmp_path / "cache",
        eval_runs_dir=tmp_path / "runs",
        eval_judge_max_calls=40,
        eval_judge_delay_seconds=0.0,
    )


@pytest.fixture
def use_settings(monkeypatch, settings):
    monkeypatch.setattr(ev, "get_settings", lambda: settings)
    return settings


@pytest.fixture
def keyed(monkeypatch, settings):
    """Settings with a (fake) Gemini key, for live-mode tests that stub the judge."""
    keyed_settings = settings.model_copy(update={"gemini_api_key": SecretStr("fake-key")})
    monkeypatch.setattr(ev, "get_settings", lambda: keyed_settings)
    return keyed_settings


def _patch_judge(monkeypatch, responses, embedder=None):
    """from_settings returns a judge over FakeLLM(responses) for the requested metrics."""
    def fake_from_settings(s, *, metrics=METRICS, **kw):
        return _judge_with(list(responses), metrics=metrics, embedder=embedder)

    monkeypatch.setattr(RagasJudge, "from_settings", fake_from_settings)


def _judge_with(responses, metrics=METRICS, embedder=None):
    return RagasJudge(
        FakeLLM(responses),
        embedder if embedder is not None else FakeEmbedder(),
        cache=JudgeCache(None),
        model_id="gemma-4-31b-it",
        metrics=metrics,
    )


def _boom(*a, **k):
    raise AssertionError("must not be called in --dry-run")


def test_dry_run_counts_and_no_llm(monkeypatch, capsys, log_two, use_settings):
    monkeypatch.setattr(llm_mod.GeminiLLM, "__init__", _boom)
    monkeypatch.setattr(emb_mod.Embedder, "__init__", _boom)
    rc = ev.main(["--from-log", str(log_two), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "eligible: 2" in out
    assert "calls needed: 4" in out
    assert "calls needed after cache hits: 4" in out
    assert "skipped: 1" in out
    assert "a03" in out
    assert "LLM calls made: 0" in out


def test_dry_run_counts_cache(monkeypatch, capsys, log_two, use_settings):
    monkeypatch.setattr(llm_mod.GeminiLLM, "__init__", _boom)
    monkeypatch.setattr(emb_mod.Embedder, "__init__", _boom)
    # Pre-populate both judge responses for a01 with the same keys the judge computes.
    # Same references the script uses, so the cache keys match.
    refs = {c["id"]: c.get("reference") for c in ev.load_cases(ev.GOLDEN_FILE)}
    samples, _ = samples_from_log([log_two], refs)
    a01 = next(s for s in samples if s.id == "a01")
    judge = ev._dry_run_judge(use_settings, METRICS, use_cache=True)
    judge.cache.put(judge._answer_request(a01)[3], answer_json())
    judge.cache.put(judge._context_request(a01)[3], context_json([("S1", True)]))
    assert judge.uncached_calls(a01) == 0

    ev.main(["--from-log", str(log_two), "--dry-run"])
    out = capsys.readouterr().out
    assert "calls needed: 4" in out
    assert "calls needed after cache hits: 2" in out
    assert "LLM calls made: 0" in out


def test_live_with_fakes_writes_out_and_summary(monkeypatch, capsys, log_two, keyed, tmp_path):
    responses = [
        answer_json(claims=(True, False)),
        context_json([("S1", True), ("R1", False), ("R2", False)]),
        answer_json(claims=(True,)),
        context_json([("S1", True), ("R1", True), ("R2", False)]),
    ]
    _patch_judge(monkeypatch, responses)
    out_path = tmp_path / "out.jsonl"

    rc = ev.main(["--from-log", str(log_two), "--out", str(out_path), "--delay", "0"])
    text = capsys.readouterr().out
    assert rc == 0
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["id"] == "a01" and first["faithfulness"] == 0.5
    assert "| faithfulness |" in text
    assert "LLM calls made: 4" in text


def test_rounding_in_summary(monkeypatch, capsys, log_two, keyed, tmp_path):
    # Two context calls only (metric subset); a perfect utilization is shown as 1.000.
    _patch_judge(monkeypatch, [context_json([("S1", True), ("R1", False), ("R2", False)])] * 2)
    ev.main(["--from-log", str(log_two), "--out", str(tmp_path / "o.jsonl"), "--delay", "0",
             "--metrics", "context_utilization"])
    text = capsys.readouterr().out
    assert "| context_utilization | 1.000 | 2 |" in text


def test_rate_limit_stops_early(monkeypatch, capsys, log_two, keyed, tmp_path):
    _patch_judge(monkeypatch, [LLMError("rate_limit", "quota")])
    out_path = tmp_path / "o.jsonl"
    ev.main(["--from-log", str(log_two), "--out", str(out_path), "--delay", "0"])
    text = capsys.readouterr().out
    assert "stopped early" in text
    assert out_path.read_text(encoding="utf-8").count("\n") == 1


def test_push_scores(monkeypatch, capsys, log_two, keyed, tmp_path):
    class FakeSink:
        def __init__(self):
            self.scores = []
            self.flushed = 0
            self.closed = 0

        def score(self, trace_id, name, value, *, data_type="NUMERIC", comment=None):
            self.scores.append({"trace_id": trace_id, "name": name, "value": value,
                                "data_type": data_type})

        def flush(self):
            self.flushed += 1

        def close(self):
            self.closed += 1

    sink = FakeSink()
    seen_tags = {}

    def fake_build(s, *, tags=(), **kw):
        seen_tags["tags"] = tags
        seen_tags["tracing"] = s.tracing
        return sink

    _patch_judge(monkeypatch, [
        answer_json(), context_json([("S1", True), ("R1", False), ("R2", False)]),
        answer_json(), context_json([("S1", True), ("R1", False), ("R2", False)]),
    ])
    monkeypatch.setattr(ev, "build_tracer", fake_build)

    ev.main(["--from-log", str(log_two), "--out", str(tmp_path / "o.jsonl"), "--delay", "0",
             "--push-scores"])
    assert seen_tags["tags"] == ("ragas",)
    assert seen_tags["tracing"] == "langfuse"  # --push-scores forces Langfuse on
    names = {s["name"] for s in sink.scores}
    assert names == {"ragas_faithfulness", "ragas_answer_relevancy", "ragas_context_utilization"}
    assert {s["trace_id"] for s in sink.scores} == {_trace(1), _trace(2)}
    assert "ragas_context_recall" not in names  # recall is None here, so it is skipped
    assert all(s["data_type"] == "NUMERIC" for s in sink.scores)
    assert sink.flushed == 1 and sink.closed == 1


def test_push_scores_without_tracer_warns(monkeypatch, capsys, log_two, keyed, tmp_path):
    _patch_judge(monkeypatch, [answer_json(), context_json([("S1", True)])] * 2)
    monkeypatch.setattr(ev, "build_tracer", lambda s, **kw: None)
    rc = ev.main(["--from-log", str(log_two), "--out", str(tmp_path / "o.jsonl"), "--delay", "0",
                  "--push-scores"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Langfuse tracer unavailable" in out


def test_missing_log(capsys, use_settings, tmp_path):
    with pytest.raises(SystemExit) as e:
        ev.main(["--from-log", str(tmp_path / "nope.jsonl"), "--dry-run"])
    assert "log not found" in str(e.value)


def test_bad_metric(log_two, use_settings):
    with pytest.raises(SystemExit) as e:
        ev.main(["--from-log", str(log_two), "--metrics", "faithfulness,bogus", "--dry-run"])
    assert e.value.code == 2


def test_ids_filter(capsys, log_two, use_settings):
    ev.main(["--from-log", str(log_two), "--ids", "a01", "--dry-run"])
    out = capsys.readouterr().out
    assert "eligible: 1" in out
    with pytest.raises(SystemExit) as e:
        ev.main(["--from-log", str(log_two), "--ids", "zzz", "--dry-run"])
    assert "unknown case ids: zzz" in str(e.value)


def test_limit_applies_after_filter(capsys, log_two, use_settings):
    ev.main(["--from-log", str(log_two), "--limit", "1", "--dry-run"])
    assert "eligible: 1" in capsys.readouterr().out


def test_metrics_subset_counts_calls(capsys, log_two, use_settings):
    ev.main(["--from-log", str(log_two), "--metrics", "faithfulness,answer_relevancy", "--dry-run"])
    out = capsys.readouterr().out
    assert "calls needed: 2" in out  # 1 answer call per sample, no context call


def test_last_log_wins(tmp_path, capsys, use_settings):
    a = write_log(tmp_path / "a.jsonl", [record("a01"), record("a02")])
    b = write_log(tmp_path / "b.jsonl", [record("a01", status="off_topic", answer="", n_ctx=0)])
    ev.main(["--from-log", str(a), "--from-log", str(b), "--dry-run"])
    out = capsys.readouterr().out
    assert "eligible: 1" in out
    assert "a01: skipped" in out


def test_no_api_key_exits_before_calls(monkeypatch, log_two, use_settings):
    def boom(*a, **k):
        raise AssertionError("from_settings must not run without a key")

    monkeypatch.setattr(RagasJudge, "from_settings", boom)
    with pytest.raises(SystemExit) as e:
        ev.main(["--from-log", str(log_two)])
    assert "GEMINI_API_KEY" in str(e.value)


def test_samples_use_golden_references(log_two):
    samples, _ = samples_from_log([log_two], {"a01": "ref text"})
    assert samples[0].reference == "ref text"
    assert samples[1].reference is None
