import json
import logging

from warehouse_agent.judge.samples import read_log, samples_from_log


def rec(cid, *, status="answered", evidence=("S1",), answer="ans", question="q?", plan=None, run_id=None, result=True):
    r = {"case": {"id": cid, "question": question, "reference": "from-log"}, "score": {}}
    if result:
        r["result"] = {
            "run_id": run_id or f"run-{cid}", "question": question, "answer": answer,
            "status": status, "route": "sql", "plan": plan,
            "evidence": [{"ref": e, "text": f"[{e}] text {e}"} for e in evidence],
        }  # fmt: skip
    return r


def write(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_off_topic_skipped_with_message(tmp_path):
    p = write(tmp_path / "l.jsonl", [rec("a15", status="off_topic", evidence=())])
    samples, skipped = samples_from_log([p], {})
    assert samples == []
    assert skipped == ["a15: skipped (status off_topic, 0 contexts)"]


def test_empty_evidence_skipped(tmp_path):
    p = write(tmp_path / "l.jsonl", [rec("a01", evidence=())])
    samples, skipped = samples_from_log([p], {})
    assert samples == [] and "a01" in skipped[0]


def test_partial_with_evidence_kept(tmp_path):
    p = write(tmp_path / "l.jsonl", [rec("a02", status="partial")])
    samples, _ = samples_from_log([p], {})
    assert [s.id for s in samples] == ["a02"]
    assert samples[0].status == "partial" and samples[0].trace_id == "run-a02"


def test_duplicate_last_wins_and_warns(tmp_path, caplog):
    p = write(tmp_path / "l.jsonl", [rec("a01", answer="old"), rec("a01", answer="new")])
    with caplog.at_level(logging.WARNING):
        records = read_log([p])
    assert records["a01"]["result"]["answer"] == "new"
    assert "duplicate" in caplog.text
    samples, _ = samples_from_log([p], {})
    assert samples[0].answer == "new"


def test_duplicate_across_files(tmp_path):
    p1 = write(tmp_path / "1.jsonl", [rec("a01", answer="one")])
    p2 = write(tmp_path / "2.jsonl", [rec("a01", answer="two")])
    samples, _ = samples_from_log([p1, p2], {})
    assert samples[0].answer == "two"


def test_route_only_record_skipped(tmp_path):
    p = write(tmp_path / "l.jsonl", [rec("a03", result=False)])
    samples, skipped = samples_from_log([p], {})
    assert samples == [] and "route-only" in skipped[0]


def test_question_from_standalone_question(tmp_path):
    p = write(
        tmp_path / "l.jsonl",
        [rec("a19", question="and in SP?", plan={"standalone_question": "Late rate in SP?"})],
    )
    samples, _ = samples_from_log([p], {})
    assert samples[0].question == "Late rate in SP?"


def test_question_falls_back_to_result_question(tmp_path):
    p = write(tmp_path / "l.jsonl", [rec("a01", plan={"standalone_question": ""})])
    samples, _ = samples_from_log([p], {})
    assert samples[0].question == "q?"


def test_reference_from_mapping_not_log(tmp_path):
    p = write(tmp_path / "l.jsonl", [rec("a01"), rec("a02")])
    samples, _ = samples_from_log([p], {"a01": "fresh ref", "a02": None})
    assert samples[0].reference == "fresh ref"
    assert samples[1].reference is None


def test_refs_from_evidence_and_golden_order(tmp_path):
    p = write(tmp_path / "l.jsonl", [rec("a10", evidence=("S1", "K1", "R2")), rec("a02")])
    samples, _ = samples_from_log([p], {})
    assert [s.id for s in samples] == ["a02", "a10"]
    assert samples[1].refs == ["S1", "K1", "R2"]
    assert samples[1].contexts[2].startswith("[R2]")


def test_ref_falls_back_to_context_ref(tmp_path):
    r = rec("a01")
    r["result"]["evidence"] = [{"text": "[K4] doc"}]
    p = write(tmp_path / "l.jsonl", [r])
    samples, _ = samples_from_log([p], {})
    assert samples[0].refs == ["K4"]
