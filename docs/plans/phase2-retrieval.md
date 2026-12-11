# Phase 2 (Retrieval): Implementation Plan

## 0. What I checked in the code and database

- `src/warehouse_agent/vectorstore.py`: `connect(dsn)` opens with `autocommit=False` and calls `register_vector`. `_ident()` validates table names. `ensure_schema` creates the HNSW cosine index (`documents_embedding_hnsw`), a btree index on `source` and a GIN index on `metadata` (default `jsonb_ops`, which supports `@>`).
- `embeddings.py`: `Embedder(model_name, batch_size, device)`. `embed_query(text) -> np.ndarray` returns an L2-normalised vector. `pick_device()` returns mps, cuda or cpu. The model loads lazily through `cached_property`.
- `documents.py`: knowledge chunks have `source_id = <file>.md`, `chunk_index` and metadata `{file, title, section}`. The intro chunk's section equals the file title ("Data caveats", "Metric definitions", "Data dictionary"). There are 33 chunks: 9 + 11 + 13.
- Database facts, queried read-only:
  - pgvector is 1.0.0 on PG 17.12.
  - `metadata->'review_score'` is a JSON number.
  - Review dates run from 2016-10-02 to 2018-08-31.
  - Score counts: 1:8813, 2:2161, 3:3624, 4:6217, 5:21614. That gives a random baseline of 25.9% for scores 1-2 and 65.6% for scores 4-5.
  - Largest categories: bed_bath_table 4441, health_beauty 3556.
- Planner behaviour, measured with EXPLAIN ANALYZE:
  - `source='knowledge'`: uses the btree index plus an exact sort, returns 33 rows, all correct.
  - `metadata @> '{"categories":["pc_gamer"]}'`: uses a GIN bitmap plus an exact sort.
  - `review_score<=2` (mid selectivity, about 26%): uses the HNSW index scan with a post-filter. With `hnsw.iterative_scan=off` it took 56 ms. With `relaxed_order` it took 2.8 ms and returned the full LIMIT.
  - Conclusion: very selective filters go exact on their own. Mid-selectivity filters need iterative scan, or they risk returning fewer rows than LIMIT and lose recall. `ef_search` defaults to 40, so LIMIT 50 needs a higher `ef_search` or iterative scan.
- bm25s source (GitHub main):
  - `BM25.retrieve(query_tokens, corpus=None, k=10, sorted=True, return_as="tuple", show_progress=True, leave_progress=False, n_threads=0, chunksize=50, backend_selection="auto", weight_mask=None)`.
  - `weight_mask` is a 1-D array of length num_docs, multiplied into the scores. Zeros give a score of 0, but those docs can still appear in the top-k, so results with `score <= 0` must be dropped.
  - The built-in tokenizer does not strip accents.
  - Stopword codes "pt" and "en" exist.
- bm25s and PyStemmer are not installed yet. Python in `.venv` is 3.12.

## 1. Design

### Package layout (new): `src/warehouse_agent/retrieval/`

| File | Contents |
|---|---|
| `__init__.py` | Re-exports `Retriever, Filters, Hit, Mode`. |
| `types.py` | `Filters`, `Hit`, `Mode`, SQL building and in-Python filter matching. |
| `fusion.py` | `rrf()`. |
| `vector.py` | `VectorSearcher` (pgvector). |
| `bm25.py` | `tokenize()`, `BM25Index`, `BM25Searcher`, `fetch_rows()`. |
| `rerank.py` | `Reranker` protocol, `CrossEncoderReranker`. |
| `retriever.py` | `Retriever` orchestration and `Retriever.from_settings()`. |

Separate files let tasks T2, T3 and T4 run in parallel without conflicts.

### Core types (`types.py`)

```python
Mode = Literal["vector", "bm25", "hybrid"]
SOURCES = ("review", "knowledge")

@dataclass(frozen=True)
class Filters:
    source: Literal["review", "knowledge"] | None = None
    min_score: int | None = None        # review_score >= (1..5)
    max_score: int | None = None        # review_score <= (1..5)
    category: str | None = None         # English category name, exact; matches if in metadata.categories
    customer_state: str | None = None   # 2-letter code; normalised to upper case
    date_from: date | None = None       # review_date >= (inclusive)
    date_to: date | None = None         # review_date <= (inclusive)

    # __post_init__ validation (raise ValueError):
    #   source not in SOURCES; scores outside 1..5; min_score > max_score; date_from > date_to;
    #   customer_state not 2 letters (upper-case it via object.__setattr__);
    #   source == "knowledge" together with any review filter.
    # Also accept date strings "YYYY-MM-DD" (convert with date.fromisoformat) because the agent will pass JSON.

    @property
    def has_review_filters(self) -> bool
    @property
    def sources(self) -> tuple[str, ...]:
        # (source,) if set; ("review",) if has_review_filters; else ("review", "knowledge")
    def to_sql(self) -> tuple[str, list]:
        # WHERE fragment with positional %s placeholders, plus params
    def matches(self, source: str, metadata: dict) -> bool:
        # same semantics in Python, used by BM25
```

`to_sql()` contract. Tests assert these exact strings. Clauses are emitted in this order and joined with `" AND "`. With no clauses it returns `("TRUE", [])`.

1. If `len(self.sources) == 1`: `source = %s`, param `sources[0]`.
2. `min_score`: `(metadata->>'review_score')::int >= %s`, param int.
3. `max_score`: `(metadata->>'review_score')::int <= %s`.
4. `category`: `metadata @> %s`, param `Jsonb({"categories": [category]})`. Use `psycopg.types.json.Jsonb`, so the GIN index is usable.
5. `customer_state`: `metadata @> %s`, param `Jsonb({"customer_state": state})`.
6. `date_from`: `metadata->>'review_date' >= %s`, param `date_from.isoformat()`. ISO strings compare correctly.
7. `date_to`: `metadata->>'review_date' <= %s`.

`matches()` mirrors this. A missing or None metadata value fails any filter that is set. Categories is a list membership test. Dates are compared as ISO strings.

`Hit` (mutable dataclass, `slots=True`):

```python
@dataclass
class Hit:
    id: int
    source: str
    source_id: str
    chunk_index: int
    content: str
    metadata: dict
    score: float = 0.0                  # final: rerank_score if reranked, else rrf_score
    vector_rank: int | None = None      # 1-based rank in the vector list
    vector_score: float | None = None   # cosine similarity = 1 - distance
    bm25_rank: int | None = None        # 1-based rank in its per-source BM25 list
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    def citation(self) -> str:
        # review    -> f"review:{source_id}"            e.g. "review:r1:o1"
        # knowledge -> f"knowledge:{metadata['file']}#{metadata['section']}"
    def to_dict(self) -> dict:          # dataclasses.asdict + "citation" key; JSON-safe (for Phase 4 tool output)
```

### Fusion (`fusion.py`)

```python
def rrf(lists: Sequence[Sequence[Hit]], k: int = 60) -> list[Hit]:
```

- Each hit scores `1 / (k + rank)`, where rank is 1-based and positional within its list. Scores are summed per `Hit.id`.
- A merged hit is a copy (`dataclasses.replace`) of the first occurrence. It carries every non-None stage field (`vector_*`, `bm25_*`) from any list that contained it.
- Set `rrf_score` and `score` to the fused value.
- Sort by score descending. Ties keep first-seen order (stable sort).
- Empty lists are ignored. Do not mutate the inputs.

### Vector search (`vector.py`)

```python
class VectorSearcher:
    def __init__(self, conn: psycopg.Connection, embed_query: Callable[[str], np.ndarray],
                 table: str = "documents", ef_search: int = 100): ...
    def search(self, query: str, filters: Filters, limit: int) -> list[Hit]: ...
```

SQL, run inside `with self.conn.transaction():` (the connection is opened with autocommit=True, so this is a real BEGIN/COMMIT and SET LOCAL scoping works):

```sql
SELECT set_config('hnsw.ef_search', %s, true);          -- str(max(ef_search, limit))
SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true);
SELECT id, source, source_id, chunk_index, content, metadata, embedding <=> %s AS distance
FROM {table}
WHERE {where}
ORDER BY embedding <=> %s
LIMIT %s
```

- Params are `[qvec, *where_params, qvec, limit]`, with `qvec = np.asarray(embed_query(query), dtype=np.float32)`.
- `SET LOCAL` cannot take bind parameters, so use `set_config(..., true)`.
- `relaxed_order` can return slightly out-of-order rows, so re-sort in Python by distance ascending.
- Return Hits with `vector_rank` (1-based after the sort) and `vector_score = 1 - distance`.
- Validate `table` with `vectorstore._ident`.
- Rationale: iterative scan fixes HNSW post-filter under-fill for mid-selectivity filters. Highly selective filters (knowledge, a rare category) already use exact plans. `hnsw.max_scan_tuples` stays at its default of 20000.

Small change in `vectorstore.py`: `def connect(dsn: str, autocommit: bool = False)`, then pass it through. Ingestion is unchanged.

### BM25 (`bm25.py`)

- Constant: `LANGUAGES = {"review": "portuguese", "knowledge": "english"}`.
- `strip_accents(text)`: NFKD normalisation, then drop combining marks (`unicodedata.combining`).
- `tokenize(text: str, language: str) -> list[str]`:
  1. lowercase;
  2. `strip_accents`;
  3. `re.findall(r"\w\w+", text)`;
  4. drop tokens in the stopword set and pure digits;
  5. stem with `Stemmer.Stemmer(language).stemWords(tokens)`, cached per language with `functools.cache`.
- Stopwords come from `bm25s.stopwords`, accent-stripped and stored as a set. Expected names: `STOPWORDS_PORTUGUESE`, `STOPWORDS_EN`. Verify first with `uv run python -c "import bm25s.stopwords as s; print([n for n in dir(s) if n.isupper()])"` and use the names actually present.
- The project tokenizes itself, rather than with `bm25s.tokenize`, for three reasons:
  - accent stripping (reviews often omit accents: "nao" and "não" must match);
  - one code path for corpus and query;
  - no dependency on bm25s vocab internals.
- `fetch_rows(conn, source: str, table="documents") -> list[Hit]`: `SELECT id, source, source_id, chunk_index, content, metadata FROM {table} WHERE source = %s ORDER BY id`.

```python
class BM25Index:
    def __init__(self, docs: list[Hit], language: str): ...
    # Tokenize all docs, keep self.vocab: set[str] of corpus tokens.
    # If docs is empty, retrieval returns [].
    # self.bm25 = bm25s.BM25(); self.bm25.index(corpus_tokens, show_progress=False)
    #   (list[list[str]] input; if the installed version rejects it, convert with
    #    bm25s.tokenization.Tokenized or index from bm25s.tokenize(..., return_ids=True)
    #    using the custom splitter; document what was done).
    def search(self, query: str, filters: Filters, limit: int) -> list[Hit]: ...
```

Steps inside `BM25Index.search`:

1. Tokenize the query with the index language. Keep only tokens in `self.vocab`. Return `[]` if none remain.
2. Build `mask = np.array([filters.matches(d.source, d.metadata) for d in docs], dtype=np.float32)`. Return `[]` if `mask.sum() == 0`. Profile this step: about 42k dict checks, expected under 30 ms. If it is slower, precompute column arrays.
3. Retrieve:

   ```python
   res, scores = self.bm25.retrieve([q_tokens], k=min(limit, n_docs),
                                    show_progress=False, n_threads=0, weight_mask=mask)
   ```

4. Drop entries with `score <= 0`. They are masked docs or docs with no matching term.
5. Return copies of the doc Hits with `bm25_rank` (1-based) and `bm25_score`.

```python
class BM25Searcher:
    def __init__(self, load_rows: Callable[[str], list[Hit]]): ...
    # Lazily builds one BM25Index per source on first use (thread-safe with a threading.Lock).
    # Records build seconds in self.build_seconds[source].
    def search(self, query: str, filters: Filters, limit: int) -> dict[str, list[Hit]]:
        # one list per source in filters.sources
    def refresh(self) -> None:
        # drop cached indexes (call after re-ingestion)
```

Build-time expectation: about 42k reviews averaging about 100 characters. The Postgres fetch (no vectors) takes under 1 s, tokenize plus stem 1-3 s, `bm25s.index` under 1 s. Total is about 2-5 s on first BM25 or hybrid query, with memory well under 100 MB. Decision: no disk cache. It adds staleness and invalidation complexity for a few seconds saved. Revisit if the measured build exceeds 10 s.

Honest limitation, which also goes in the README: English questions share almost no tokens with Portuguese reviews, so review BM25 mostly helps with Portuguese terms, product words that are the same in both languages, and codes. For the English knowledge docs, BM25 is fully useful.

### Reranker (`rerank.py`)

```python
class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...

class CrossEncoderReranker:
    def __init__(self, model_name: str, max_length: int = 512, batch_size: int = 32,
                 device: str | None = None): ...
    @cached_property
    def model(self):  # lazy import + load
        from sentence_transformers import CrossEncoder
        return CrossEncoder(self.model_name, max_length=self.max_length,
                            device=self._device or pick_device())
    def score(self, query, passages) -> list[float]:
        if not passages: return []
        return self.model.predict([(query, p) for p in passages], batch_size=self.batch_size,
                                  show_progress_bar=False, convert_to_numpy=True).astype(float).tolist()
```

- Import `pick_device` from `warehouse_agent.embeddings`.
- Default model: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, about 470 MB.
- Alternative: `BAAI/bge-reranker-v2-m3`, about 2.3 GB in fp32. It is slower but stronger cross-lingually.
- Both are free and run locally.

### Orchestration (`retriever.py`)

```python
class Retriever:
    def __init__(self, vector: VectorSearcher | None, bm25: BM25Searcher | None,
                 reranker: Reranker | None = None, *, rrf_k: int = 60, candidates: int = 50,
                 rerank_top_n: int = 50, default_mode: Mode = "hybrid",
                 default_rerank: bool = True): ...

    @classmethod
    def from_settings(cls, settings: Settings | None = None, table: str = "documents") -> "Retriever":
        # s = settings or get_settings()
        # conn = connect(s.pg_dsn, autocommit=True)
        # embedder = Embedder(s.embedding_model, s.embedding_batch_size)
        # vector = VectorSearcher(conn, embedder.embed_query, table, s.vector_ef_search)
        # bm25 = BM25Searcher(lambda src: fetch_rows(conn, src, table))
        # reranker = CrossEncoderReranker(s.reranker_model, s.reranker_max_length, s.reranker_batch_size)
        # All models stay lazy: nothing loads until the first search.

    def search(self, query: str, k: int = 10, mode: Mode | None = None,
               filters: Filters | None = None, rerank: bool | None = None) -> list[Hit]: ...
    def close(self) -> None   # close the connection if this instance owns it
```

Algorithm for `search`:

1. Validate the arguments:
   - `query.strip()` must be non-empty, or raise `ValueError`;
   - k must be between 1 and 100;
   - mode must be one of the three values.
2. Apply defaults: `mode = mode or default_mode`, `rerank = default_rerank if rerank is None else rerank`, `filters = filters or Filters()`.
3. Set `n = max(self.candidates, k)`.
4. Build the candidate lists:
   - `vector` or `hybrid`: append `self.vector.search(query, filters, n)` to `lists`.
   - `bm25` or `hybrid`: extend `lists` with each per-source list from `self.bm25.search(query, filters, n)`. Per-source BM25 scores are not comparable, so each source is its own RRF list.
5. Fuse with `fused = rrf(lists, self.rrf_k)`. Every mode goes through RRF, so `score` semantics stay uniform. A single list keeps its order.
6. If rerank is on and a reranker exists:
   - take `top = fused[:max(self.rerank_top_n, k)]`;
   - compute `s = reranker.score(query, [h.content for h in top])`;
   - set `rerank_score` and `score` on each hit;
   - sort `top` by rerank score descending (stable), then return `top[:k]`.
7. Otherwise return `fused[:k]`.

If `vector` is None and the mode needs it, raise `RuntimeError`. The same applies to bm25. If rerank is requested and `reranker` is None, raise `ValueError` with a clear message.

Phase 4 usage: the agent tool wraps `retriever.search(q, k, mode, Filters(**args))` and returns `[h.to_dict() for h in hits]`. Each item carries a `citation`.

### Config additions (`config.py`, Settings) and `.env.example`

```python
# Retrieval
retrieval_mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
retrieval_candidates: int = Field(default=50, gt=0, le=500)   # per-retriever candidate list size
rrf_k: int = Field(default=60, gt=0)
vector_ef_search: int = Field(default=100, gt=0, le=1000)
rerank_enabled: bool = True
reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
rerank_top_n: int = Field(default=50, gt=0, le=500)
reranker_max_length: int = Field(default=512, gt=0)
reranker_batch_size: int = Field(default=32, gt=0)
```

Add this to `.env.example` after the Embeddings block:

```
# --- Retrieval ---------------------------------------------------------
# All local and free: pgvector, an in-memory BM25 index and a local cross-encoder.
# Default search mode: vector, bm25 or hybrid (reciprocal rank fusion of both).
RETRIEVAL_MODE=hybrid
# Candidates each retriever returns before fusion and reranking.
RETRIEVAL_CANDIDATES=50
# Reciprocal rank fusion constant (60 is the usual value).
RRF_K=60
# HNSW search breadth; higher = better recall, slower. Filtered queries also use
# pgvector's iterative index scan so filters do not starve the result list.
VECTOR_EF_SEARCH=100
# Cross-encoder reranking of the top RERANK_TOP_N fused candidates. Runs locally (MPS/CPU).
# First use downloads the model (~470 MB). BAAI/bge-reranker-v2-m3 is stronger on
# English-question/Portuguese-review pairs but ~2.3 GB and slower.
RERANK_ENABLED=true
RERANKER_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
RERANK_TOP_N=50
RERANKER_MAX_LENGTH=512
RERANKER_BATCH_SIZE=32
```

Dependencies: `uv add bm25s PyStemmer`. No other additions: numpy, scipy, sentence-transformers and torch are already present.

### Eval data (labels derived from `docs/knowledge/*.md`)

Label format is `"<file>#<section>"`, matching `f"{hit.source_id}#{hit.metadata['section']}"`. A question counts as a hit if any expected label appears.

`eval/retrieval_knowledge.jsonl`, one JSON object per line, `{"question": ..., "expected": [...]}`:

```
{"question": "How is gross merchandise value calculated?", "expected": ["metrics.md#GMV (gross merchandise value)"]}
{"question": "Does revenue include shipping costs?", "expected": ["metrics.md#Total revenue"]}
{"question": "How do I compute the average basket value per order?", "expected": ["metrics.md#AOV (average order value)"]}
{"question": "How should I count unique customers?", "expected": ["metrics.md#Number of customers", "data_caveats.md#Customer identity", "data_dictionary.md#customers"]}
{"question": "What share of buyers come back to purchase again?", "expected": ["metrics.md#Repeat customer rate"]}
{"question": "How many days does it take for an order to arrive?", "expected": ["metrics.md#Delivery time"]}
{"question": "When is an order considered late?", "expected": ["metrics.md#Late delivery rate"]}
{"question": "Which review scores count as bad reviews?", "expected": ["metrics.md#Negative and positive reviews"]}
{"question": "How expensive is shipping compared to the product price?", "expected": ["metrics.md#Freight ratio"]}
{"question": "Into how many monthly payments do credit card buyers split a purchase?", "expected": ["metrics.md#Installments", "data_dictionary.md#order_payments"]}
{"question": "Which order statuses should be excluded from sales figures?", "expected": ["metrics.md#Metric definitions", "metrics.md#Number of orders"]}
{"question": "Which months have complete order data?", "expected": ["data_caveats.md#Date coverage"]}
{"question": "Why are sales so high in November 2017?", "expected": ["data_caveats.md#Black Friday spike"]}
{"question": "What language are the customer comments written in?", "expected": ["data_caveats.md#Reviews are in Portuguese"]}
{"question": "Some orders are marked delivered but have no delivery date", "expected": ["data_caveats.md#Delivered orders without a delivery date"]}
{"question": "What should I do with products that have no category?", "expected": ["data_caveats.md#Missing product data", "data_dictionary.md#products"]}
{"question": "Can I look up products by their name?", "expected": ["data_caveats.md#Product listings have no text"]}
{"question": "Are seller names available in the data?", "expected": ["data_caveats.md#Anonymised identifiers"]}
{"question": "Which column tells me when an order was placed?", "expected": ["data_dictionary.md#orders"]}
{"question": "How do I know how many units of a product were in an order?", "expected": ["data_dictionary.md#order_items"]}
{"question": "What payment methods can customers use?", "expected": ["data_dictionary.md#order_payments"]}
{"question": "Is review_id unique?", "expected": ["data_dictionary.md#order_reviews"]}
{"question": "How do I get English names for product categories?", "expected": ["data_dictionary.md#category_translation"]}
{"question": "How do I map zip codes to latitude and longitude?", "expected": ["data_dictionary.md#geolocation"]}
{"question": "Why do my totals double when I join payments and items?", "expected": ["data_dictionary.md#How the tables join"]}
```

`eval/retrieval_reviews.jsonl` is a cheap proxy set. Fields are `query`, `expect_scores` (scores consistent with the query's sentiment) and `keywords` (lowercase, accent-free Portuguese stems):

```
{"query": "product arrived broken or damaged", "expect_scores": [1, 2], "keywords": ["quebr", "danific", "defeit", "avari", "amassad"]}
{"query": "my order never arrived", "expect_scores": [1, 2], "keywords": ["nao receb", "nao cheg", "ainda nao", "nunca cheg"]}
{"query": "I received a different product from the one I ordered", "expect_scores": [1, 2, 3], "keywords": ["errad", "diferente", "outro produto", "troc"]}
{"query": "only part of my order was delivered, items are missing", "expect_scores": [1, 2, 3], "keywords": ["falt", "apenas", "so veio", "incomplet", "so receb"]}
{"query": "the seller does not answer my messages", "expect_scores": [1, 2], "keywords": ["respond", "resposta", "contato", "retorno"]}
{"query": "the product is fake, not original", "expect_scores": [1, 2, 3], "keywords": ["falsific", "original", "replica", "pirat"]}
{"query": "very fast delivery, arrived before the expected date", "expect_scores": [4, 5], "keywords": ["rapid", "antes do prazo", "antes da data", "chegou antes"]}
{"query": "excellent quality, I recommend this seller", "expect_scores": [4, 5], "keywords": ["recomend", "otim", "excelente", "qualidade"]}
```

Proxy metrics per mode, over the top 10 with `Filters(source="review")`:

- `score_agreement@10`: share of hits whose `review_score` is in `expect_scores`. Print the random baseline from DB counts: 25.9% for [1,2], 65.6% for [4,5], 34.4% for [1,2,3].
- `keyword@10`: share of hits whose `strip_accents(content.lower())` contains any keyword.

## 2. Tasks

Parallelism map:

- T1 runs first.
- After T1, T2, T3, T4 and T5 can run in parallel. T5 can also start immediately.
- T6 needs T2, T3 and T4.
- T7 needs T5 and T6.
- T8 runs last.

The file sets are disjoint, so no conflicts.

All commands run from `/Users/chiragjain/Claude projects/ask-the-warehouse` (quote the path: it contains a space). Docker Postgres is running. Never instantiate a real `Embedder.model` or `CrossEncoder` in tests. Do not commit.

---

### T1. Dependencies, config, core types, fusion

Dependencies: none.

Files:

- `pyproject.toml` and `uv.lock` (via uv)
- `src/warehouse_agent/config.py`
- `.env.example`
- `src/warehouse_agent/retrieval/__init__.py`
- `src/warehouse_agent/retrieval/types.py`
- `src/warehouse_agent/retrieval/fusion.py`
- `tests/conftest.py`
- `tests/test_retrieval_types.py`
- `tests/test_config.py`

Steps:

1. Run `uv add bm25s PyStemmer`, then verify with `uv run python -c "import bm25s, Stemmer; print(bm25s.__version__, Stemmer.Stemmer('portuguese').stemWord('entregas'))"`.
2. Add the Settings fields and `.env.example` block from section 1 verbatim, following the existing comment style.
3. Write `types.py` (`Mode`, `SOURCES`, `Filters`, `Hit`) and `fusion.py` (`rrf`) exactly as specified.
4. Write `retrieval/__init__.py`. It exports `Filters, Hit, Mode, rrf` for now. T6 adds `Retriever`. To avoid a later edit conflict, T1 writes the final version with a lazy export:

   ```python
   def __getattr__(name):
       if name == "Retriever":
           from warehouse_agent.retrieval.retriever import Retriever
           return Retriever
       raise AttributeError(name)
   ```

   Also set `__all__ = ["Filters", "Hit", "Mode", "Retriever", "rrf"]`.
5. Add `os.environ.setdefault("HF_HUB_OFFLINE", "1")` at the top of `tests/conftest.py`, with a comment that tests must never download models.
6. Add tests.

Tests in `tests/test_retrieval_types.py`:

- `Filters().to_sql() == ("TRUE", [])` and `Filters().sources == ("review", "knowledge")`.
- `Filters(source="knowledge").to_sql() == ("source = %s", ["knowledge"])`.
- `Filters(min_score=1, max_score=2)`:
  - `sources == ("review",)`;
  - the SQL equals `"source = %s AND (metadata->>'review_score')::int >= %s AND (metadata->>'review_score')::int <= %s"`;
  - the params equal `["review", 1, 2]`.
- `Filters(category="pc_gamer", customer_state="sp", date_from="2018-01-01", date_to=date(2018,1,31))`:
  - the SQL contains `metadata @> %s` twice and the two date clauses;
  - the Jsonb params' `.obj` equal `{"categories": ["pc_gamer"]}` and `{"customer_state": "SP"}`;
  - the date params equal `"2018-01-01"` and `"2018-01-31"`.
- `ValueError` cases: `min_score=0`; `min_score=4, max_score=2`; `source="knowledge", min_score=1`; `customer_state="SPX"`; `source="tweets"`; `date_from > date_to`.
- `matches`:
  - review metadata `{"review_score": 1, "categories": ["pc_gamer"], "customer_state": "SP", "review_date": "2018-01-21"}` matches a combination of all filters;
  - it fails `min_score=2`, `category="toys"` and `date_to="2018-01-20"`;
  - knowledge metadata fails any review filter and passes `Filters()`;
  - source mismatch fails.
- `Hit.citation()` for a review (`"review:r1:o1"`) and for knowledge (`"knowledge:metrics.md#Freight ratio"`). `to_dict()` includes `"citation"` and is `json.dumps`-able.
- `rrf`:
  - lists `[h1,h2,h3]` and `[h3,h1]` with k=60 give order `[1,3,2]`;
  - the scores are `pytest.approx(1/61+1/62)`, `pytest.approx(1/63+1/61)` and `pytest.approx(1/62)`;
  - stage fields merge (a hit with `vector_rank` in list A and `bm25_rank` in list B carries both);
  - inputs are not mutated;
  - an empty input gives `[]`;
  - a single list keeps its order.

Also add one config test in `tests/test_config.py`: the defaults (`retrieval_mode == "hybrid"`, `rrf_k == 60`, `reranker_model` is the mmarco id) and that `RETRIEVAL_MODE=foo` raises `ValidationError`.

Verify: `uv run pytest -q tests/test_retrieval_types.py tests/test_config.py`

Done when those tests pass, the full `uv run pytest -q` still passes, and `uv run python -c "from warehouse_agent.retrieval import Filters, Hit, rrf"` works.

---

### T2. Vector search (pgvector)

Dependencies: T1.

Files:

- `src/warehouse_agent/vectorstore.py` (`connect` gets the `autocommit` kwarg only)
- `src/warehouse_agent/retrieval/vector.py`
- `tests/test_retrieval_vector.py`

Spec: `VectorSearcher` as in section 1. Use `_ident` from vectorstore. Build the SQL with `str.format` for the table and the filter fragment only; every value goes through params.

Tests are integration tests that skip if Postgres is down. Copy the fixture pattern from `tests/test_vectorstore.py` with `TABLE = "documents_test_vec"` and `DIM = 4`. Create the table with `ensure_schema(c, DIM, table=TABLE)` and insert through `sync_source` using a fake embed that maps text to fixed 4-d unit vectors.

Corpus:

| Source | source_id | Score | State | Categories | Date | Vector |
|---|---|---|---|---|---|---|
| review | a | 1 | SP | ["toys"] | 2018-01-10 | [1,0,0,0] |
| review | b | 5 | RJ | ["toys"] | 2017-05-01 | [0.9,0.1,0,0] normalised |
| review | c | 2 | SP | ["bed_bath_table"] | 2018-03-01 | [0,1,0,0] |
| knowledge | m.md (chunk 0) | - | - | - | - | [1,0,0,0], metadata `{file, title, section}` |

Simplest way to set exact vectors: `FakeEmbed` keyed by a dict `text -> vector`. Use the connection from `connect(dsn, autocommit=True)` for the searcher. The embed_query fake returns `[1,0,0,0]`.

Assertions:

1. No filters, limit 10: all 4 returned, sorted by `vector_score` descending, `vector_rank` equal to `[1..4]`, `vector_score` of the exact match `== pytest.approx(1.0)`.
2. `Filters(source="knowledge")` returns only `m.md`.
3. `Filters(max_score=2)` returns `{a, c}` only.
4. `Filters(category="toys", customer_state="SP")` returns `{a}`.
5. `Filters(date_from="2018-01-01")` returns `{a, c}`.
6. `limit=1` returns 1 row.
7. An invalid table name raises `ValueError`.
8. After `search`, the connection is not in a transaction: `conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE`.

Also add a non-DB unit test that `connect` accepts `autocommit`. Signature check only: `inspect.signature(connect).parameters["autocommit"].default is False`.

Verify: `uv run pytest -q tests/test_retrieval_vector.py tests/test_vectorstore.py`

Manual check on the real table: no model needed, use a stored vector as the query. Confirm the filtered plan uses HNSW and returns the full limit:

```
uv run python -c "
import psycopg; from warehouse_agent.config import get_settings
from warehouse_agent.vectorstore import connect
from warehouse_agent.retrieval.vector import VectorSearcher
from warehouse_agent.retrieval.types import Filters
c = connect(get_settings().pg_dsn, autocommit=True)
v = c.execute(\"select embedding from documents where source='review' limit 1\").fetchone()[0]
s = VectorSearcher(c, lambda q: v.to_numpy())
for f in [Filters(source='knowledge'), Filters(max_score=2), Filters(category='bed_bath_table', max_score=2), Filters(customer_state='AC')]:
    hits = s.search('x', f, 50); print(f, len(hits), all(f.matches(h.source, h.metadata) for h in hits))
"
```

Expected: knowledge gives 33; the others give 50 (AC may have fewer than 50 reviews; then the count equals the AC review count); every row prints `True`.

Done when the tests pass (or skip cleanly with Postgres down), the manual check matches, and `tests/test_vectorstore.py` still passes.

---

### T3. BM25

Dependencies: T1.

Files:

- `src/warehouse_agent/retrieval/bm25.py`
- `tests/test_retrieval_bm25.py`

Spec: `strip_accents`, `tokenize`, `fetch_rows`, `BM25Index`, `BM25Searcher` and `LANGUAGES` as in section 1.

Before coding, run a 5-line smoke check in `uv run python -c ...`:

- `bm25s.BM25().index([["a","b"],["b","c"]], show_progress=False)` accepts a list of token lists;
- `retrieve([["b"]], k=2, show_progress=False, weight_mask=np.array([0,1],dtype=np.float32))` returns `(docs, scores)` arrays of shape (1, 2);
- note the masked doc's score of 0.

Adapt the indexing call if the installed version needs a different input, and record the finding in a module comment.

Unit tests (no DB, no model; Hits built in memory):

- `strip_accents("não é rápido") == "nao e rapido"`.
- `tokenize("Não recebi o produto!", "portuguese")`:
  - contains `stem("recebi")` and `stem("produto")`, computed with `Stemmer.Stemmer("portuguese")` on the accent-stripped word;
  - does not contain "nao" if "nao" is a stopword after stripping, otherwise skip that assertion;
  - does not contain "o".
- `tokenize("Deliveries were late", "english")` gives `stem` of "deliveries" and "late", and no "were".

A tiny review corpus of 5 docs gives these results:

| id | Text | Score |
|---|---|---|
| 1 | "Produto chegou quebrado" | 1 |
| 2 | "Entrega rápida, recomendo" | 5 |
| 3 | "Não recebi o produto" | 1 |
| 4 | "Produto ótimo, entrega no prazo" | 5 |
| 5 | "Veio quebrada a tampa" | 2 |

- `"quebrado"` returns ids {1, 5}, with 1 ranked first. Both stem to the same root after stripping; if the stemmer differs, assert only that 1 is in the results.
- `"entrega rapida"` (no accent) ranks 2 first. This proves accent folding.
- `"quebrado"` with `Filters(min_score=2)` returns only 5, so masking works and zero scores are dropped.
- `"xyzzy"` returns `[]`.
- A filter matching nothing returns `[]`.
- `limit` above the corpus size does not raise.
- `bm25_rank` is 1-based and `bm25_score > 0`.

Knowledge corpus of 3 English docs: `"freight ratio"` returns the freight doc first.

`BM25Searcher` uses a fake `load_rows` that counts calls:

- the first search builds lazily;
- a second search does not reload;
- `refresh()` forces a reload;
- `Filters()` returns a dict with both keys;
- `Filters(source="knowledge")` returns only the knowledge key and never loads reviews.

Integration test (skip if Postgres is down): `fetch_rows` against a `documents_test_bm25` table created with `ensure_schema` + `sync_source` returns Hits with the correct fields, ordered by id.

Verify: `uv run pytest -q tests/test_retrieval_bm25.py`

Real-data timing check:

```
uv run python -c "
import time; from warehouse_agent.config import get_settings
from warehouse_agent.vectorstore import connect
from warehouse_agent.retrieval.bm25 import BM25Searcher, fetch_rows
from warehouse_agent.retrieval.types import Filters
c = connect(get_settings().pg_dsn, autocommit=True)
s = BM25Searcher(lambda src: fetch_rows(c, src))
t = time.perf_counter(); r = s.search('produto quebrado', Filters(source='review'), 10); print(time.perf_counter()-t, s.build_seconds)
print([h.content[:60] for h in r['review'][:5]])
t = time.perf_counter(); s.search('entrega atrasada', Filters(max_score=2), 50); print('query s', time.perf_counter()-t)
"
```

Expected: build under 10 s, a query under 100 ms, and top results mention quebrado/quebrada. Report the numbers in the task summary.

Done when the tests pass and the timing numbers are recorded.

---

### T4. Reranker

Dependencies: T1.

Files:

- `src/warehouse_agent/retrieval/rerank.py`
- `tests/test_retrieval_rerank.py`

Spec: the `Reranker` Protocol and `CrossEncoderReranker` from section 1. The model loads lazily, and `sentence_transformers` is imported inside the property.

Tests (no download):

- Constructing `CrossEncoderReranker("some/model")` does not load anything. Check that `"model" not in r.__dict__` and that `sentence_transformers.CrossEncoder` was not called (monkeypatch `sentence_transformers.CrossEncoder` with a fake that records calls).
- With the fake CrossEncoder whose `predict` returns `np.array([len(p) for q, p in pairs])`, `score("q", ["aa", "a"]) == [2.0, 1.0]`. The constructor gets `max_length` and `device`, and `predict` gets `batch_size` and `show_progress_bar=False`.
- `score("q", []) == []`, and the model is not loaded.
- With an explicit `device="cpu"`, the device is passed through.

Verify: `uv run pytest -q tests/test_retrieval_rerank.py`

Done when the tests pass with `HF_HUB_OFFLINE=1` (set by conftest) and no network.

---

### T5. Eval data files

Dependencies: none. Can run first.

Files:

- `eval/retrieval_knowledge.jsonl`
- `eval/retrieval_reviews.jsonl`

Spec: write the lines from section 1 exactly, one JSON object per line, UTF-8.

Verify each knowledge label exists in the database:

```
uv run python -c "
import json, psycopg; from warehouse_agent.config import get_settings
c = psycopg.connect(get_settings().pg_dsn)
have = {f\"{s}#{m['section']}\" for s, m in c.execute(\"select source_id, metadata from documents where source='knowledge'\")}
qs = [json.loads(l) for l in open('eval/retrieval_knowledge.jsonl')]
missing = [e for q in qs for e in q['expected'] if e not in have]; print(len(qs), 'questions; missing:', missing)
for l in open('eval/retrieval_reviews.jsonl'): json.loads(l)
"
```

Done when the output shows 25 questions, `missing: []`, and the review file parses.

---

### T6. Retriever orchestration

Dependencies: T2, T3, T4.

Files:

- `src/warehouse_agent/retrieval/retriever.py`
- `tests/test_retriever.py`

Spec: `Retriever.__init__`, `from_settings`, `search` and `close` as in section 1. `__init__.py` already lazy-exports `Retriever` (T1); do not edit it unless the lazy export is broken.

Unit tests use fakes only:

- `FakeVector.search` returns a fixed Hit list with `vector_rank` set and records its args.
- `FakeBM25.search` returns `{"review": [...], "knowledge": [...]}` filtered by `filters.sources`.
- `FakeReranker.score` returns `[float(len(p)) for p in passages]` and records the number of passages.

Cases:

- `mode="vector", rerank=False` gives the vector order; `score == rrf_score`; the BM25 fake is not called.
- `mode="bm25"` fuses the two per-source lists. A doc ranked 1 in both lists cannot happen because ids are distinct. Assert interleaving: ranks 1, 1, 2, 2 from review and knowledge.
- `mode="hybrid"` gives the RRF order of all lists. A doc present in vector and bm25 ranks first and carries both `vector_rank` and `bm25_rank`.
- With `rerank=True`:
  - the reranker receives `min(rerank_top_n, len(fused))` passages;
  - results are ordered by rerank score;
  - `score == rerank_score`;
  - `rrf_score` is preserved;
  - the output length is k.
- `k` larger than `candidates`: the searchers are called with `limit == k`.
- Defaults: a Retriever built with `default_mode="vector", default_rerank=False` and `search(q)` uses vector without rerank.
- Errors:
  - an empty query raises `ValueError`;
  - `k=0` raises `ValueError`;
  - `mode="foo"` raises `ValueError`;
  - `rerank=True` with `reranker=None` raises `ValueError`;
  - `mode="bm25"` with `bm25=None` raises `RuntimeError`.
- `filters` are passed through unchanged to both searchers.

Integration test (skip if Postgres is down): use table `documents_test_ret` and the T2-style corpus with 4-d vectors. Build:

```python
Retriever(VectorSearcher(conn, fake_embed_query, TABLE), BM25Searcher(lambda s: fetch_rows(conn, s, TABLE)), FakeReranker())
```

Then run a hybrid search with `Filters(max_score=2)`. All hits must satisfy the filter, the hits must include a review whose text matches the query term, and every result's `to_dict()` must be JSON-serialisable.

Verify: `uv run pytest -q tests/test_retriever.py`

Done when the tests pass and `uv run python -c "from warehouse_agent.retrieval import Retriever; r = Retriever.from_settings(); print(r)"` constructs without loading any model (fast, under 3 s) and then closes.

---

### T7. Evaluation script

Dependencies: T5, T6.

Files: `scripts/eval_retrieval.py`. Follow the style of `scripts/ingest.py`: module docstring with usage, argparse, `main()`.

Usage:

```
uv run python scripts/eval_retrieval.py                 # all modes, knowledge + review proxy
uv run python scripts/eval_retrieval.py --show 3        # also print top-3 review hits per query (hybrid+rerank)
uv run python scripts/eval_retrieval.py --modes vector,hybrid+rerank
```

Behaviour:

1. `r = Retriever.from_settings()`.
2. Warm-up, timed and printed separately: one `vector` query, which loads the embedder; one `bm25` query, which builds the indexes (print `r.bm25.build_seconds`); one reranked query, which loads the reranker.
3. Run configurations `MODES = {"vector": ("vector", False), "bm25": ("bm25", False), "hybrid": ("hybrid", False), "vector+rerank": ("vector", True), "hybrid+rerank": ("hybrid", True)}`, filtered by `--modes`.
4. Knowledge eval: for each question, `search(q, k=10, mode, Filters(source="knowledge"), rerank)`.
   - Labels are `f"{h.source_id}#{h.metadata['section']}"`.
   - First relevant rank: `hit@1`, `hit@5`, `MRR@10` (0 if no hit within 10).
   - Time each call with `time.perf_counter`.
   - Fail fast (sys.exit) if any expected label is missing from the database.
5. Review proxy: for each query, `search(q, k=10, mode, Filters(source="review"), rerank)`. Compute `score_agreement@10` and `keyword@10` as defined in section 1, using `strip_accents` from `retrieval.bm25`. Print the random baseline per expect_scores set, from a `SELECT count(*) ... GROUP BY review_score` on the database.
6. Filter sanity check, for hybrid+rerank only:
   - query `"product arrived broken"` with `Filters(category="bed_bath_table", max_score=2)`;
   - query `"delivery was late"` with `Filters(customer_state="RJ", date_from="2018-01-01")`;
   - assert every hit satisfies `filters.matches`, and print the counts (expect 10).
7. Print one markdown table:

   `| Mode | Knowledge hit@1 | hit@5 | MRR@10 | Review score agreement@10 | Review keyword@10 | Median latency (ms) | p95 latency (ms) |`

   Latency covers the knowledge and review queries together after warm-up. Use `statistics.median` and `statistics.quantiles(n=20)[18]` for p95.
8. Print the model names (`EMBEDDING_MODEL`, `RERANKER_MODEL`), the device and the candidate settings, so results are reproducible.
9. With `--show N`: for each review query, print the top-N hybrid+rerank hits as `score | review_score | content[:120]`.

No tests for the script itself. Keep metric helpers as small pure functions (`first_relevant_rank(labels, expected) -> int | None`, `mrr(ranks)`) inside the script.

Verify: `uv run python scripts/eval_retrieval.py --modes vector,bm25 --show 2`. The first full run downloads the reranker (about 470 MB, one time, free).

Done when the script runs end to end for all modes and prints the table, with no exceptions.

---

### T8. Integration, eval run, README

Dependencies: all of the above. Run in the main session or by one subagent.

Steps:

1. `uv run pytest -q`: all pass. DB-backed tests run, not skipped, because Postgres is up.
2. `uv run python scripts/eval_retrieval.py --show 3 | tee /dev/stderr`. Capture the table and the warm-up timings: BM25 build seconds, model load seconds and the reranker download.
3. Check the default. If hybrid+rerank does not beat hybrid on MRR@10 or on review score agreement, keep `RERANK_ENABLED=true` only if the latency is acceptable (median under 500 ms). Otherwise flip the default to `false` in `config.py` and `.env.example`, and note the reason in the README. Do the same for `RETRIEVAL_MODE` if vector beats hybrid on both metrics.
4. README updates:
   - Status line: "Phases 0, 1 and 2 (retrieval) are done."
   - Roadmap: tick `[x] Phase 2: retrieval (vector, BM25, hybrid + reranker)`.
   - Stack table: add `| Retrieval | pgvector + BM25 (bm25s), RRF fusion, local cross-encoder reranker |`.
   - New `## Retrieval` section after Ingestion. Content:
     - a short description of the modes;
     - filters (source, score range, category, state, date range);
     - pgvector iterative scan for filtered queries;
     - BM25 built in memory at first use (measured N s, no disk cache; call `refresh()` after re-ingestion);
     - the honest note that BM25 barely matches English questions to Portuguese reviews and earns its keep on the knowledge docs and Portuguese keywords;
     - RRF k=60;
     - the reranker model and how to swap it via `RERANKER_MODEL`;
     - a 5-line Python usage example with `Retriever.from_settings().search(...)`;
     - how to run the eval;
     - the results table pasted from step 2, plus the dataset sizes (25 knowledge questions, 8 review proxy queries) and the hardware ("Apple M5, MPS");
     - one sentence on the limits: 33-chunk knowledge corpus, labels written by the doc author, review metrics are proxies not relevance judgements.
   - Project layout: mention `eval/` now holds the retrieval sets.
5. Run `git status` to confirm the changed files match the plan: no stray files and no `.env`. Do not commit; the main agent commits after review.

Done when the suite is green, the eval table is in the README, any default flip is justified in the README, and the working tree contains only the planned files.

## 3. Risks and open questions

1. **Cross-lingual reranking quality.** mmarco-mMiniLMv2 was trained mostly on same-language translated pairs. English-query and Portuguese-review reranking may not beat plain e5 vector search. The eval's review proxy will show it. Fallback: `RERANKER_MODEL=BAAI/bge-reranker-v2-m3`, which is about 2.3 GB fp32 and multiple times slower; consider fp16 on MPS. Memory is tight with 16 GB shared with Docker: e5 is about 1.1 GB plus 0.5 GB for MiniLM.
2. **BM25 noise in hybrid for reviews.** English queries rarely match Portuguese tokens. When they do (cognates such as "produto" or "original"), RRF can push weak lexical matches into the fused list and dilute vector precision. Watch hybrid against vector on review score agreement. If hybrid is worse, the simplest fix is a per-source default (hybrid for knowledge, vector plus rerank for reviews). Flagged and not built.
3. **pgvector filtered recall.** `relaxed_order` with the default `hnsw.max_scan_tuples=20000` can still under-fill for filters that are selective but not selective enough for the planner to pick an exact plan, roughly 0.1-2% of rows. Example: a small category combined with a score range. The T2 manual check and the T7 filter check catch this. Mitigation if seen: raise `hnsw.max_scan_tuples` via `set_config`, or, when the filter count is small, `SET LOCAL enable_indexscan = off` to force exact search. Not built.
4. **bm25s version drift.** `weight_mask` and the list-of-strings indexing must be confirmed on the installed version (the T3 smoke check). Masked docs return a score of 0, not exclusion, so post-filter by `score > 0` is mandatory.
5. **Knowledge eval saturation.** With 33 chunks, hit@5 will be close to 1.0 for all modes. hit@1 and MRR are the discriminating numbers. The labels were written from the docs, so they are biased toward lexical overlap, which favours BM25.
6. **BM25 index staleness.** The index is built once per process. Phase 4 and Phase 5 services must call `retriever.bm25.refresh()` after ingestion, or restart.
7. **Concurrency.** One psycopg connection is shared. That is fine for a single-user agent; Phase 5 (FastAPI) may need a pool (`psycopg_pool`). Not in scope.
8. **Open questions for the user:**
   - Should reranking be on by default, given its latency cost? The plan decides from eval data in T8.
   - Should `Filters` accept lists of categories or states? Phase 4 might want "electronics or computers". Kept single-valued for simplicity.
   - Should English queries be translated to Portuguese for BM25? That would need an LLM call. Out of scope for the no-paid-API constraint; the free Gemini tier is possible later.
