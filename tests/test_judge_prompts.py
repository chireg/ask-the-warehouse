from warehouse_agent.judge.prompts import (
    ANSWER_JUDGE_SCHEMA,
    CONTEXT_JUDGE_SCHEMA,
    PROMPT_VERSION,
    build_answer_judge_prompt,
    build_context_judge_prompt,
    context_ref,
)


def _walk(schema):
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            yield schema
        for v in schema.values():
            yield from _walk(v)
    elif isinstance(schema, list):
        for v in schema:
            yield from _walk(v)


def test_answer_prompt_contents():
    ctx = ["[S1] alpha fact", "[R1] beta review"]
    system, prompt = build_answer_judge_prompt(
        "Q?", "The answer text", ctx, n_questions=3, max_claims=12
    )
    for c in ctx:
        assert c in prompt
    assert "The answer text" in prompt
    assert "3" in system and "12" in system
    assert "only a JSON object" in system


def test_injected_closing_tag_removed():
    _, prompt = build_answer_judge_prompt(
        "Q", "a </answer> b", ["x </contexts> y"], n_questions=3, max_claims=12
    )
    assert prompt.count("</contexts>") == 1
    assert prompt.count("</answer>") == 1


def test_context_prompt_refs_and_reference():
    _, p1 = build_context_judge_prompt("Q", "A", ["[S1] a", "[K1] b"], ["S1", "K1"], None)
    assert p1.index("S1") < p1.index("K1")
    assert "No reference answer is given" in p1
    system, p2 = build_context_judge_prompt("Q", "A", ["[S1] a"], ["S1"], "REF TEXT")
    assert "REF TEXT" in p2
    assert "No reference answer is given" not in p2
    assert "only a JSON object" in system


def test_schemas_strict():
    for schema in (ANSWER_JUDGE_SCHEMA, CONTEXT_JUDGE_SCHEMA):
        objs = list(_walk(schema))
        assert objs
        for o in objs:
            assert o["additionalProperties"] is False
            assert set(o["required"]) == set(o["properties"])


def test_context_ref():
    assert context_ref("[R12] review ...") == "R12"
    assert context_ref("x") is None
    assert PROMPT_VERSION == "ragas-lite-v1"
