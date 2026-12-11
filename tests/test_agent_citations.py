from warehouse_agent.agent.citations import check_answer, strip_refs
from warehouse_agent.agent.types import Evidence

S1 = Evidence("S1", "sql", "sql:abc", "t", {"rows": [["AL", 0.2393]], "row_count": 1})
R1 = Evidence("R1", "review", "review:a:b", "t")
R2 = Evidence("R2", "review", "review:c:d", "t")
EV = [S1, R1, R2]


def test_valid_answer():
    r = check_answer("Late rate is 23.9% [S1]; customers complain [R1, R2].", EV)
    assert [e.ref for e in r.used] == ["S1", "R1", "R2"]
    assert r.unknown_refs == [] and not r.uncited and r.unsupported_numbers == []


def test_unknown_ref_removed():
    r = check_answer("See [R9] and [S1]", EV)
    assert "[R9]" not in r.text and r.text == "See and [S1]"
    assert r.unknown_refs == ["R9"]


def test_unknown_inside_group():
    r = check_answer("[R1, R7]", EV)
    assert r.text == "[R1]" and r.unknown_refs == ["R7"]


def test_uncited():
    assert check_answer("no refs here", EV).uncited
    assert not check_answer("no refs here", []).uncited


def test_unsupported_number():
    r = check_answer("About 70% of customers complain [R1]", EV)
    assert r.unsupported_numbers == ["70%"]


def test_ignored_numbers():
    assert check_answer("top 5 states, score 1 or 2, in 2017 [S1]", EV).unsupported_numbers == []
    r = check_answer("There were 123 orders [S1]", EV, question="why 123 orders?")
    assert r.unsupported_numbers == []
    assert check_answer("There were 123 orders [S1]", EV).unsupported_numbers == ["123"]


def test_unique_in_order():
    r = check_answer("[R2] x [R1] y [R2] z [R1]", EV)
    assert [e.ref for e in r.used] == ["R2", "R1"]


def test_strip_refs():
    assert "[" not in strip_refs("a [S1] b [R1, R2]")


def test_numbers_without_sql_flagged():
    assert check_answer("Revenue was 5,000 BRL", []).unsupported_numbers == ["5,000"]
