import json
from datetime import date

import pytest

from warehouse_agent.retrieval import Filters, Hit, rrf

REVIEW_META = {
    "review_score": 1,
    "categories": ["pc_gamer"],
    "customer_state": "SP",
    "review_date": "2018-01-21",
}
KNOWLEDGE_META = {"file": "metrics.md", "title": "Metrics", "section": "Freight ratio"}


def hit(i: int, **kw) -> Hit:
    return Hit(id=i, source="review", source_id=f"r{i}:o{i}", chunk_index=0, content="x", metadata={}, **kw)


def test_empty_filters():
    f = Filters()
    assert f.to_sql() == ("TRUE", [])
    assert f.sources == ("review", "knowledge")


def test_knowledge_source_sql():
    assert Filters(source="knowledge").to_sql() == ("source = %s", ["knowledge"])


def test_score_filters_imply_review_source():
    f = Filters(min_score=1, max_score=2)
    assert f.sources == ("review",)
    sql, params = f.to_sql()
    assert sql == (
        "source = %s AND (metadata->>'review_score')::int >= %s"
        " AND (metadata->>'review_score')::int <= %s"
    )
    assert params == ["review", 1, 2]


def test_category_state_and_dates_sql():
    f = Filters(category="pc_gamer", customer_state="sp", date_from="2018-01-01", date_to=date(2018, 1, 31))
    sql, params = f.to_sql()
    assert sql.count("metadata @> %s") == 2
    assert "metadata->>'review_date' >= %s" in sql
    assert "metadata->>'review_date' <= %s" in sql
    assert params[1].obj == {"categories": ["pc_gamer"]}
    assert params[2].obj == {"customer_state": "SP"}
    assert params[3:] == ["2018-01-01", "2018-01-31"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_score": 0},
        {"max_score": 6},
        {"min_score": 4, "max_score": 2},
        {"source": "knowledge", "min_score": 1},
        {"customer_state": "SPX"},
        {"source": "tweets"},
        {"date_from": "2018-02-01", "date_to": "2018-01-01"},
    ],
)
def test_invalid_filters(kwargs):
    with pytest.raises(ValueError):
        Filters(**kwargs)


def test_matches_review():
    f = Filters(max_score=2, category="pc_gamer", customer_state="SP", date_from="2018-01-01", date_to="2018-01-31")
    assert f.matches("review", REVIEW_META)
    assert not Filters(min_score=2).matches("review", REVIEW_META)
    assert not Filters(category="toys").matches("review", REVIEW_META)
    assert not Filters(date_to="2018-01-20").matches("review", REVIEW_META)


def test_matches_knowledge_and_source():
    assert Filters().matches("knowledge", KNOWLEDGE_META)
    assert not Filters(min_score=1).matches("knowledge", KNOWLEDGE_META)
    assert not Filters(source="review").matches("knowledge", KNOWLEDGE_META)


def test_missing_metadata_fails_filter():
    assert not Filters(category="pc_gamer").matches("review", {})


def test_citations_and_to_dict():
    r = Hit(id=1, source="review", source_id="r1:o1", chunk_index=0, content="x", metadata=REVIEW_META)
    k = Hit(id=2, source="knowledge", source_id="metrics.md", chunk_index=1, content="y", metadata=KNOWLEDGE_META)
    assert r.citation() == "review:r1:o1"
    assert k.citation() == "knowledge:metrics.md#Freight ratio"
    assert json.loads(json.dumps(k.to_dict()))["citation"] == "knowledge:metrics.md#Freight ratio"


def test_rrf_fuses_and_orders():
    h1, h2, h3 = hit(1), hit(2), hit(3)
    out = rrf([[h1, h2, h3], [h3, h1]], k=60)
    assert [h.id for h in out] == [1, 3, 2]
    assert out[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert out[1].score == pytest.approx(1 / 63 + 1 / 61)
    assert out[2].score == pytest.approx(1 / 62)
    assert out[0].rrf_score == out[0].score


def test_rrf_merges_stage_fields_without_mutating():
    a = hit(1, vector_rank=2, vector_score=0.9)
    b = hit(1, bm25_rank=5, bm25_score=3.0)
    out = rrf([[a], [b]])
    assert len(out) == 1
    assert (out[0].vector_rank, out[0].bm25_rank) == (2, 5)
    assert a.bm25_rank is None and a.rrf_score is None and a.score == 0.0
    assert b.vector_rank is None


def test_rrf_empty_and_single():
    assert rrf([]) == []
    assert rrf([[], []]) == []
    assert [h.id for h in rrf([[hit(3), hit(1), hit(2)]])] == [3, 1, 2]
