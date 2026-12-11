import duckdb

from warehouse_agent.documents import knowledge_documents, review_documents, split_markdown


def _reviews(warehouse, **kw):
    with duckdb.connect(str(warehouse), read_only=True) as conn:
        return {d.metadata["review_id"]: d for d in review_documents(conn, **kw)}


def test_only_reviews_with_real_text(warehouse):
    docs = _reviews(warehouse)
    # r3 has no text; r4 is just "."
    assert set(docs) == {"r1", "r2"}


def test_review_text_joins_title_and_flattens_newlines(warehouse):
    d = _reviews(warehouse)["r1"]
    assert d.content == "Ótimo. Chegou rápido, recomendo"
    assert d.source == "review" and d.source_id == "r1:o1" and d.chunk_index == 0


def test_review_metadata(warehouse):
    m = _reviews(warehouse)["r1"].metadata
    assert m["review_score"] == 5
    assert m["review_date"] == "2017-10-11"
    assert m["customer_state"] == "SP"
    assert m["seller_ids"] == ["s1", "s2"]
    # Translated where possible, Portuguese name as fallback.
    assert m["categories"] == ["health_beauty", "pc_gamer"]


def test_review_without_category_gets_empty_list(warehouse):
    assert _reviews(warehouse)["r2"].metadata["categories"] == []


def test_limit_counts_kept_reviews(warehouse):
    assert len(_reviews(warehouse, limit=1)) == 1


def test_split_markdown_sections():
    text = (
        "# Title\n\nIntro text.\n\n## First\n\nBody one.\n\n```sql\n## not a heading\n```\n\n"
        "## Second\n\nBody two.\n\n## Empty\n"
    )
    title, sections = split_markdown(text)
    assert title == "Title"
    assert [h for h, _ in sections] == ["Title", "First", "Second"]
    assert "## not a heading" in sections[1][1]


def test_knowledge_documents_prefix_title(tmp_path):
    (tmp_path / "metrics.md").write_text("# Metrics\n\n## GMV\n\nSum of price.\n")
    (tmp_path / "notes.txt").write_text("ignored")
    docs = knowledge_documents(tmp_path)
    assert len(docs) == 1
    assert docs[0].content == "Metrics: GMV\n\nSum of price."
    assert (docs[0].source, docs[0].source_id, docs[0].chunk_index) == ("knowledge", "metrics.md", 0)


def test_real_knowledge_docs_parse():
    from warehouse_agent.config import get_settings

    docs = knowledge_documents(get_settings().knowledge_dir)
    assert len(docs) > 10
    assert all(d.content.strip() for d in docs)
