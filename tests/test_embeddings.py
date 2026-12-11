from warehouse_agent.embeddings import prefixes_for


def test_e5_models_get_prefixes():
    assert prefixes_for("intfloat/multilingual-e5-base") == ("query: ", "passage: ")
    assert prefixes_for("intfloat/e5-small-v2") == ("query: ", "passage: ")


def test_other_models_get_none():
    assert prefixes_for("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") == ("", "")
    # "e5" in the organisation name alone does not count.
    assert prefixes_for("e5org/some-model") == ("", "")
