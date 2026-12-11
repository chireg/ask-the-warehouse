from warehouse_agent.agent.plan import parse_plan
from warehouse_agent.agent.prompts import MESSAGES

CATS = ["bed_bath_table", "health_beauty"]


def parse(data, cats=CATS, q="the question"):
    return parse_plan(data, question=q, categories=cats)


def test_sql_plan():
    plan, w = parse({"route": "sql", "sql_question": "How many orders?", "language": "en"})
    assert plan.route == "sql" and plan.retrieval is None
    assert plan.sql_question == "How many orders?"
    assert plan.standalone_question == "the question" and w == []


def test_retrieval_plan_category_canonical():
    plan, _ = parse(
        {"route": "retrieval", "review_query": "atraso", "max_score": 2, "category": "Bed_Bath_Table"}
    )
    assert plan.retrieval.category == "bed_bath_table"
    assert plan.retrieval.max_score == 2
    assert plan.retrieval.min_score is None  # 0 means none


def test_unknown_category_and_score_conflict():
    plan, w = parse({"route": "retrieval", "review_query": "x", "category": "nope"})
    assert plan.retrieval.category is None and any("category" in x for x in w)
    plan, w = parse({"route": "retrieval", "review_query": "x", "min_score": 5, "max_score": 2})
    assert plan.retrieval.min_score is None and plan.retrieval.max_score is None and w
    plan, _ = parse({"route": "retrieval", "review_query": "x", "category": "any"}, cats=[])
    assert plan.retrieval.category == "any"


def test_state():
    plan, _ = parse({"route": "retrieval", "review_query": "x", "customer_state": "sp"})
    assert plan.retrieval.customer_state == "SP"
    plan, _ = parse({"route": "retrieval", "review_query": "x", "customer_state": "SPX"})
    assert plan.retrieval.customer_state is None


def test_dates():
    plan, w = parse({"route": "retrieval", "review_query": "x", "date_from": "2017-13-45"})
    assert plan.retrieval.date_from is None and w
    plan, w = parse(
        {"route": "retrieval", "review_query": "x", "date_from": "2018-01-01", "date_to": "2017-01-01"}
    )
    assert plan.retrieval.date_from is None and plan.retrieval.date_to is None and w
    plan, _ = parse({"route": "retrieval", "review_query": "x", "date_from": "2017-01-01"})
    assert plan.retrieval.date_from == "2017-01-01"


def test_bind_only_for_both():
    plan, _ = parse({"route": "sql", "sql_question": "q", "bind_from_sql": "category"})
    assert plan.retrieval is None
    plan, _ = parse({"route": "retrieval", "review_query": "x", "bind_from_sql": "category"})
    assert plan.retrieval.bind_from_sql is None
    plan, _ = parse(
        {"route": "both", "sql_question": "q", "review_query": "x", "bind_from_sql": "category"}
    )
    assert plan.retrieval.bind_from_sql == "category"


def test_none_route():
    plan, _ = parse({"route": "none", "none_reason": "off_topic", "reply": ""})
    assert plan.reply == MESSAGES["en"]["off_topic"] and plan.retrieval is None
    plan, _ = parse({"route": "none", "none_reason": "off_topic", "language": "pt"})
    assert plan.reply == MESSAGES["pt"]["off_topic"]
    plan, _ = parse({"route": "none", "none_reason": "bogus", "reply": "r" * 700})
    assert plan.none_reason == "unanswerable" and len(plan.reply) == 600


def test_fallback():
    for bad in (None, {"route": "banana"}, "x"):
        plan, w = parse(bad, q="why late?")
        assert plan.route == "retrieval" and plan.language == "en"
        assert plan.retrieval.review_query == "why late?" == plan.retrieval.knowledge_query
        assert w == ["planner output invalid; searching reviews and docs"]


def test_language():
    for raw, want in [("PT-BR", "pt"), ("pt_br", "pt"), ("pt", "pt"), ("fil", "fil"), ("", "en"),
                      ("english", "en"), ("x", "en")]:
        plan, _ = parse({"route": "sql", "language": raw, "sql_question": "q"})
        assert plan.language == want, raw


def test_empty_sql_question_both():
    plan, w = parse({"route": "both", "standalone_question": "stand", "review_query": "x"})
    assert plan.sql_question == "stand" and w


def test_no_queries_uses_standalone():
    plan, w = parse({"route": "retrieval", "standalone_question": "stand"})
    assert plan.retrieval.review_query == "stand" and w


def test_truncation():
    plan, _ = parse({"route": "both", "sql_question": "s" * 900, "review_query": "r" * 900,
                     "knowledge_query": "k" * 900})
    assert len(plan.sql_question) == 500
    assert len(plan.retrieval.review_query) == 300 and len(plan.retrieval.knowledge_query) == 300
