# Architecture

How the system is built: components, the path of one question, data flows, trust boundaries and
failure behaviour. Reasons are in the [decision records](decisions/README.md); measured numbers
are in [results.md](results.md).

## 1. Scope

"Ask the Data Warehouse" answers business questions about the Olist Brazilian e-commerce dataset.
It combines text-to-SQL over 9 tables with retrieval over about 42k Portuguese customer reviews
and 33 English knowledge chunks. It cites its sources.
Everything runs on one machine. The LLM is the Gemini free tier. Embeddings and reranking run
locally. Postgres and Langfuse run in Docker on `127.0.0.1`.
Limits: it serves one user at a time (section 10), has no authentication or TLS, and sends
every question to Google's free tier (section 8).

## 2. System overview

```mermaid
flowchart LR
    subgraph local["Local Python processes"]
        chat["Streamlit chat\nscripts/chat.py\n127.0.0.1:8501"]
        api["FastAPI\nwarehouse_agent.api\n127.0.0.1:8000"]
        cli["CLI\nscripts/ask.py"]
        agent["Agent (LangGraph)"]
        sqltool["SqlTool"]
        retr["Retriever"]
        models["Local models\ne5 embedder, cross-encoder reranker\nMPS or CPU"]
        duck[("DuckDB file\ndata/warehouse.duckdb")]
    end
    subgraph docker["Docker (127.0.0.1 only)"]
        vdb[("vectordb\nPostgres 17 + pgvector")]
        lf["Langfuse stack\nweb, worker, postgres,\nclickhouse, redis, minio"]
    end
    subgraph ext["External"]
        gem["Gemini API, free tier\nanswer and review translation:\ngemini-3.5-flash-lite\njudge: gemma-4-31b-it"]
        ant["Anthropic API"]
    end
    chat -->|"HTTP POST /ask, POST /translate"| api
    api --> agent
    cli --> agent
    agent --> sqltool --> duck
    agent --> retr --> vdb
    retr --> models
    agent -->|"1-4 calls per question"| gem
    api -->|"translation: 0-1 call per answer"| gem
    agent -.->|"optional, async"| lf
    agent -.->|"code path only, never called live"| ant
```

The diagram omits the eval scripts and the judge (see [results.md](results.md)). The table below
shows default behaviour; `RETRIEVAL_MODE`, `LLM_PROVIDER` and `TRACING` change what runs.

| Component | Path | Responsibility | Runs where | LLM calls |
|---|---|---|---|---|
| Warehouse build | `src/warehouse_agent/warehouse.py` | Loads the 9 CSVs into DuckDB | `scripts/ingest.py` | 0 |
| Vector store | `src/warehouse_agent/vectorstore.py` | `documents` table, HNSW index, sync by content hash | Postgres | 0 |
| Embeddings | `src/warehouse_agent/embeddings.py` | e5 model with `query: ` and `passage: ` prefixes | Local, MPS or CPU | 0 |
| Documents | `src/warehouse_agent/documents.py` | Builds review documents and splits knowledge markdown at `##` | In process | 0 |
| Retrieval | `src/warehouse_agent/retrieval/` | `vector.py`, `bm25.py`, `fusion.py` (RRF), `rerank.py`, `retriever.py`, `types.py` | In process plus Postgres | 0 |
| SQL guard and executor | `src/warehouse_agent/sql/guard.py`, `executor.py` | sqlglot validation, forced LIMIT, regenerated AST; read-only sandboxed DuckDB with a timeout | In process | 0 |
| SQL context and compare | `src/warehouse_agent/sql/context.py`, `compare.py` | Prompt context (schema, row counts, categories, knowledge chunks); result-set comparison for the SQL eval | In process | 0 |
| SQL tool | `src/warehouse_agent/sql/tool.py` | `SqlTool`, `ask_sql`, `run_sql`, repair loop | In process | 1 to 1 + `SQL_MAX_REPAIRS` |
| LLM wrapper | `src/warehouse_agent/llm.py` | `GeminiLLM`, `AnthropicLLM`, `FakeLLM`, retries, error kinds | In process | the calls themselves |
| Agent core | `src/warehouse_agent/agent/` | `agent.py` (`Agent.ask`, never raises), `graph.py` (the LangGraph DAG; the only file that imports LangGraph), `budget.py` (call cap), `types.py` (`Plan`, `Evidence`, `AgentResult`) | In process | 0 to 4 |
| Agent planning and evidence | `src/warehouse_agent/agent/` | `plan.py` (planner JSON validation with fallback), `prompts.py` (prompts, schemas, canned en/pt messages), `evidence.py` (bounded citable evidence) | In process | 0 |
| Agent checks | `src/warehouse_agent/agent/` | `citations.py` (reference check), `numbers.py` (number parsing and matching), `scoring.py` (golden-set scoring, eval only) | In process | 0 |
| Agent tracing | `src/warehouse_agent/agent/` | `trace.py` (`Tracer` protocol, no-op, safe wrapper), `langfuse_tracer.py` | In process | 0 |
| Judge | `src/warehouse_agent/judge/` | RAGAS-style metrics, Gemma runner, cache, prompts | Eval only | 2 per sample |
| API | `src/warehouse_agent/api.py` | `POST /ask`, `POST /translate`, `GET /health`, lock, warm-up thread, translation prefetch | `uvicorn`, one worker | up to 4 per `/ask`; 0 or 1 per answer for translation |
| Review translation | `src/warehouse_agent/translate.py` | `Translator`: cited reviews to English for display, one batched call, shared in-flight calls, memory and disk cache (`.cache/translate`) | In process | 0 or 1 per answer |
| Chat display | `scripts/chat.py` | Shows money in USD at `USD_PER_BRL` and reviews in English. Display only: the agent, checks and evals stay in BRL and Portuguese | Streamlit | 0 (calls the API) |
| Scripts | `scripts/` | `download_data`, `ingest`, `check_services`, `ask`, `chat` (Streamlit), `eval_retrieval`, `eval_sql`, `eval_agent`, `eval_ragas` | Local | see each script |
| Docker services | `docker-compose.yml` | `vectordb` (Postgres 17 + pgvector, `127.0.0.1:5432`); Langfuse (web `127.0.0.1:3000`, worker, postgres, clickhouse, redis, minio) | Docker | 0 |


## 3. Request lifecycle

### 3.1 Agent graph

```mermaid
flowchart TD
    %% agent-graph
    START --> plan
    plan -->|"route sql or both"| sql
    plan -->|"route retrieval, or planner JSON invalid"| retrieve
    plan -->|"route none, or planner LLM error"| finish
    sql -->|"retrieval planned, or SQL not_answerable fallback"| retrieve
    sql -->|"otherwise"| answer
    retrieve --> answer
    answer --> check
    check --> finish
    finish --> END
```

These are the edges `build_graph()` compiles in `src/warehouse_agent/agent/graph.py`;
`tests/test_docs.py` compares them. The diagram omits state fields and the tracing wrapper.

Invalid planner JSON gives a fallback `retrieval` plan (the question is both queries), so the
graph takes `plan -> retrieve`. Only a planner `LLMError` takes `plan -> finish`, with status `error`.

| Node | LLM calls | What it does | Failure behaviour | Langfuse span type |
|---|---|---|---|---|
| `plan` | 1 | Reads the question and the last `AGENT_HISTORY_TURNS` turns. Returns route (`sql`, `retrieval`, `both`, `none`), language, standalone question, queries, filters | `LLMError` gives a canned "model unavailable" reply and status `error`. Invalid JSON gives the fallback retrieval plan and a warning | chain |
| `sql` | 0 to 2 | Calls `SqlTool` through the budget with `reserve=1`. Stores the `SqlResult` | `not_answerable` adds a note and, if no retrieval was planned, a fallback retrieval plan. Other errors go to `failures` and the run continues | tool |
| `retrieve` | 0 | Searches knowledge (`AGENT_KNOWLEDGE_K` hits, no rerank) and reviews (`AGENT_REVIEW_K` hits, rerank by default). Applies `bind_from_sql` | Retriever missing or raising goes to `failures`. An empty filtered review search retries once unfiltered and adds a note | retriever |
| `answer` | 0 to 1 | Builds bounded evidence and asks for `{answer, insufficient}` | No evidence: canned reply, no call. Call cap used up, `LLMError` or bad JSON: deterministic `fallback_answer` | chain |
| `check` | 0 | Removes unknown refs, flags uncited answers and unsupported numbers | Warns only. Skipped for canned answers | guardrail |
| `finish` | 0 | Sets the final status | Never fails | span |

At most 4 calls with the default cap. A `sql` route that repairs once uses plan 1, sql 2 and answer 1.

### 3.2 Request sequence for a `both` question

```mermaid
sequenceDiagram
    participant U as User
    participant C as Chat
    participant A as API
    participant G as Agent
    participant B as Budget
    participant M as Gemini
    participant S as SqlTool
    participant D as DuckDB
    participant R as Retriever
    participant P as pgvector
    participant T as Tracer
    U->>C: question
    C->>A: POST /ask with history
    A->>A: take the lock
    A->>G: ask(question, history)
    G->>T: start_run
    G->>B: plan call
    B->>M: complete (cap checked first), plan JSON back to Agent
    G->>B: sql call wrap with reserve=1
    B->>M: SQL generation
    M-->>S: sql and notes
    S->>S: sqlglot guard
    S->>D: run in read-only sandbox
    D-->>G: rows
    G->>R: search with bind_from_sql
    R->>P: e5 query embedding, HNSW search with filters
    R->>R: cross-encoder rerank
    G->>G: build evidence S1, K1, R1
    G->>B: answer call
    B->>M: complete, answer JSON back to Agent
    G->>G: deterministic check
    G->>T: end_run (background export)
    G-->>A: AgentResult
    A-->>C: AgentResult.to_dict() as JSON
```

The diagram omits retries, the repair call and the `finish` node. The tracer only enqueues
spans; a background thread exports them.

### 3.3 Calls and tokens per route

These are estimates from the Phase 4 plan (section 1.4), with no SQL repair. The call cap is
`AGENT_MAX_LLM_CALLS=4`.

| Route | Typical calls | Maximum calls at defaults | Estimated input tokens | Estimated output tokens |
|---|---:|---:|---:|---:|
| `none` | 1 | 1 | 1.6k | 150 |
| `retrieval` | 2 | 2 | 4.1k | 550 |
| `sql` | 3 | 4 | 5.1k | 570 |
| `both` | 3 | 4 | 6.7k | 720 |

- A repair adds about 2.2k input tokens.
- The plan assumed 40% `sql`, 25% `retrieval`, 25% `both` and 10% `none`: about 2.6 calls per question.
- Measured on the 20-question agent eval: 47 calls, mean 2.35, maximum 3 per question
  ([results.md](results.md)).
- The cap counts attempts before sending. Transport retries are counted in `llm_retries`, not
  against the cap. Whether they count against Gemini's daily quota is unknown.

Limit: the token figures are plan estimates. The measured token totals are in results.md.

## 4. Text-to-SQL

```mermaid
flowchart TD
    q["Question"] --> ctx["Prompt: schema with row counts and category values,\n2 pinned rule chunks, top SQL_CONTEXT_CHUNKS knowledge chunks"]
    ctx --> llm["One LLM call returns JSON with sql and notes"]
    llm --> guard["sqlglot guard:\none statement, SELECT or WITH or set operations,\ntable allowlist, denied functions, forced LIMIT,\nAST regenerated"]
    guard -->|"valid"| exec["Fresh read-only DuckDB connection:\nexternal access off, memory limit,\nlocked config, interrupt timeout"]
    exec -->|"ok"| res["SqlResult"]
    guard -->|"validation error"| rep["Repair: error text only, never rows,\nat most SQL_MAX_REPAIRS times"]
    exec -->|"execution error"| rep
    rep --> llm
```

The diagram omits the `not_answerable` result and the budget check on each call.

Context for the prompt:
- The schema comes with row counts and the known category values.
- Two chunks are always included: `metrics.md#Metric definitions` and
  `data_dictionary.md#How the tables join`.
- `SQL_KNOWLEDGE=retriever` adds the top `SQL_CONTEXT_CHUNKS` (4) chunks from the retriever,
  or all chunks if Postgres is down. Other values: `all`, `pinned`.

Guardrails (all in `sql/guard.py` and `sql/executor.py`):
- one statement only; `SELECT`, `WITH` or set operations only;
- DDL, DML, `PRAGMA`, `SET`, `ATTACH`, `COPY`, `EXPORT`, `INSTALL`, `LOAD` and `CALL` rejected;
- `FROM` and `JOIN` only on the 9 warehouse tables or CTEs, with no table functions or file
  paths;
- file, network and metadata functions denied (`read_*`, `glob`, `getenv`, `duckdb_*`, ...);
- `LIMIT` forced to at most `SQL_MAX_ROWS` (200), with truncation reported;
- the SQL that runs is the validated AST regenerated by sqlglot, so the guard and DuckDB never
  disagree about what the query is;
- execution on a fresh read-only connection with `enable_external_access=false`, no extension
  auto-install or auto-load, no Python replacement scans, a memory limit (`SQL_MEMORY_LIMIT`,
  2GB) and the configuration locked;
- a timeout through `interrupt()` after `SQL_TIMEOUT_SECONDS` (10);
- every failure returns as a structured `SqlResult`, never an exception.

Repair rules: at most `SQL_MAX_REPAIRS` repairs (default 1), each one more LLM call through the
budget. The repair prompt gets the error text, never result rows.

Residual risk: the guard stops unsafe SQL, not wrong SQL. A valid query can answer a different
question than the user asked. One of the 20 golden questions (q15) shows this. See
[ADR-0008](decisions/0008-sql-guard-and-sandbox.md) and [results.md](results.md).

## 5. Retrieval

`Retriever.search(query, k, mode, filters, rerank)` searches reviews and knowledge chunks.

| Mode | How it works |
|---|---|
| `vector` (default) | pgvector cosine search on e5 embeddings |
| `bm25` | bm25s keyword search, Portuguese stemming and accent stripping. Reviews and knowledge get separate indexes |
| `hybrid` | Vector and BM25 lists fused with reciprocal rank fusion, `RRF_K=60` |

The default is vector plus a local cross-encoder rerank (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`);
see [ADR-0003](decisions/0003-vector-plus-rerank-default.md).

Details:
- Each retriever returns up to `RETRIEVAL_CANDIDATES` (50). The reranker rescores the top
  `RERANK_TOP_N` (50) fused hits.
- Filters: source (`review` or `knowledge`), review score range, product category, customer
  state and review date range.
- Filtered vector queries use pgvector's iterative index scan (`hnsw.iterative_scan` set to
  `relaxed_order`), so a selective filter still returns a full list. `VECTOR_EF_SEARCH` is 100.
- BM25 indexes are built in memory on first use and are not cached on disk. Call
  `retriever.bm25.refresh()` after re-ingestion, or the index is stale.
- In the agent, the knowledge search uses no rerank. The review search reranks when
  `RERANK_ENABLED` is true.
- `bind_from_sql`: the category or state filter comes from the first SQL row. With no usable
  value, the search runs unbound and a warning is recorded.

Limits:
- BM25 barely matches English questions to Portuguese reviews (only shared words such as
  cognates). It helps on the English knowledge docs and on Portuguese keywords.
- The knowledge corpus is 33 chunks; review metrics are proxies ([results.md](results.md)).

## 6. Evidence and citations

The answer LLM never sees raw tool output. `agent/evidence.py` builds numbered blocks.

| Ref | Source |
|---|---|
| `S1` | The SQL result: the model's stated definition and a row preview. The SQL text is not shown to the answer LLM |
| `K1`, `K2`, ... | Knowledge chunks |
| `R1`, `R2`, ... | Reviews |

Caps, all settings ([ADR-0010](decisions/0010-bounded-fenced-evidence.md)):
- SQL rows shown: 20 (`AGENT_SQL_PREVIEW_ROWS`); characters per cell: 80 (`AGENT_MAX_CELL_CHARS`).
- Characters per review: 300 (`AGENT_REVIEW_MAX_CHARS`); per knowledge chunk: 800
  (`AGENT_KNOWLEDGE_MAX_CHARS`); evidence total: 12,000 (`AGENT_MAX_EVIDENCE_CHARS`).
- Reviews retrieved: 8 (`AGENT_REVIEW_K`); knowledge chunks retrieved: 3 (`AGENT_KNOWLEDGE_K`).

`check_answer` in `agent/citations.py` runs after the answer:
- It removes references not in the evidence and lists them as unknown. It marks an answer as
  uncited when there is evidence but no valid reference.
- It parses numbers in the answer (English and Portuguese formats, with `k`, `thousand`,
  `million`, `mil` and `milhões` scales and `%`). It skips small integers (10 or less), years
  from 2000 to 2030, ISO dates and numbers that appear in the question.
- It compares each remaining number with the numbers in the SQL evidence, within the tolerance
  of the written decimals. A percent value also matches a fraction times 100.
- It lists numbers with no match as unsupported.

The checks warn and do not block. A failed check does not trigger a retry, because a retry would
cost a call. See [ADR-0009](decisions/0009-deterministic-citation-checks.md).

Limits:
- The number check is heuristic. It can pass a wrong answer that also contains a matching
  number, and it can flag a correct derived number. The a14 case is the recorded example. See
  [results.md](results.md).
- Only SQL numbers are checked. Numbers taken from reviews or knowledge chunks are not.
- There is no verifier LLM call. Faithfulness is checked offline by the judge only.

## 7. Ingestion

```mermaid
flowchart LR
    dl["scripts/download_data.py\nabout 43 MB"] --> raw["data/raw/\n9 CSVs"]
    raw -->|"ingest.py --only warehouse"| duck[("data/warehouse.duckdb\n9 tables")]
    duck -->|"reviews with text: 42,429"| emb["Local e5 embedding\npassage: prefix"]
    kn["docs/knowledge/*.md\nsplit at ## headings\n33 chunks"] --> emb
    emb -->|"vector(768)"| pg[("Postgres documents table\nHNSW cosine index")]
    pg --- hash["content_hash sha256\nskips unchanged documents on re-runs"]
```

The diagram omits the `--limit` trial option. `--only vectors` runs the lower half and
`--only warehouse` the upper half.

DuckDB tables and row counts (from `docs/PROGRESS.md` section 4): `orders` 99,441;
`order_items` 112,650; `order_payments` 103,886; `order_reviews` 99,224; `customers` 99,441;
`sellers` 3,095; `products` 32,951; `category_translation` 71; `geolocation` 1,000,163. That is
about 1.55M rows in total.

The `documents` table holds 42,429 reviews and 33 knowledge chunks (13 from `metrics.md`, 11 from
`data_dictionary.md` and 9 from `data_caveats.md`, counted with `knowledge_documents` in Phase 7). A review is embedded when its
title or message is non-empty, so 42,429 of the 99,224 reviews are in it. Each review document
carries its score, order status, customer state, review date, categories and seller ids as
filterable fields.

- The DuckDB load takes about 2 seconds. The first vector run downloads the e5 model (about
  1.1 GB).
- Reviews stay in Portuguese ([ADR-0002](decisions/0002-local-multilingual-embeddings.md)).
- The vector column is sized from `EMBEDDING_DIM` (768). Another embedding model needs a new
  dimension and a full re-ingest.

Limits:
- Ingestion holds a write lock on `data/warehouse.duckdb`. A query during ingestion returns a
  structured `execution` error.
- Re-runs skip unchanged hashes and delete rows missing from the source, except in a `--limit`
  trial run. The two stores load in separate steps and can be out of sync if one fails.

## 8. Trust boundaries and guardrails

| Boundary | Untrusted input | Control | Residual risk |
|---|---|---|---|
| User question to planner and SQL prompt | Free text, may contain instructions | Wrapped in `<question>` tags. Length cap `AGENT_MAX_QUESTION_CHARS` (1000). Planner and SQL output are JSON checked against a schema | A crafted question can still steer the plan or the SQL text. The SQL guard and the sandbox limit the damage |
| LLM-written SQL to DuckDB | Any SQL the model writes | Guard plus sandbox ([ADR-0008](decisions/0008-sql-guard-and-sandbox.md)). The executed SQL is the regenerated AST | Valid but wrong SQL. Read access to the 9 tables is by design |
| Review text and cell values to answer prompt | Customers wrote the reviews. Cell values come from the data | Wrapped in `<evidence>` tags and capped. The answer LLM has no tools | A review can mislead the answer text. The worst case is a wrong or odd answer, not an action |
| LLM answer to user | Any claim | References limited to real ids. Unsupported numbers flagged. Warnings only | Unsupported claims in prose are not detected at run time |
| Data sent to Google's free tier | Schema, knowledge chunks, up to 20 SQL rows, up to 8 reviews at 300 characters each, and the question | Caps above. Anthropic path off by default | Google may use free-tier prompts to improve its products. Do not use this setup with data you cannot send there |
| Network exposure | Other hosts on the network | API, chat, Postgres and Langfuse bind to `127.0.0.1` | Any local process or user on the machine can reach them. No authentication |
| Secrets | `.env` holds the Gemini key and Langfuse keys | `.env` is git-ignored. Keys are `SecretStr` in `Settings`. The GitHub repo is public | A leaked `.env` leaks the keys. Compose defaults for internal service passwords are dev-only |
| Paid provider | `LLM_PROVIDER=anthropic` | Scripts need `--allow-paid`. The code path is tested only with fakes | The `AnthropicLLM` path has never been run live |
| Langfuse content | Prompts, answers and review text in traces | Stored on the local Langfuse only. `TRACING_CAPTURE_CONTENT=false` sends sizes only | Anyone with Langfuse access can read captured content |

## 9. Failure modes

| Situation | Behaviour | LLM calls | Status |
|---|---|---|---|
| Empty or too-long question | Rejected before the graph | 0 | `error` |
| Planner `LLMError` (`rate_limit`, `auth`, `config`, `api`, `refusal`) | Canned "model unavailable" message | 1 attempted | `error` |
| Planner output invalid | Fallback plan: route `retrieval`, both queries equal the question, language `en`, a warning | 1 + 1 | `answered` or `partial` |
| Route `none` | `plan.reply`, or a canned reply for the `none_reason` | 1 | `off_topic`, `unanswerable` or `clarify` |
| SQL `not_answerable`, no retrieval planned | Fallback retrieval with the standalone question, and a note for the answer | 2 to 3 | `answered` or `partial` |
| SQL error (validation, execution, timeout, LLM or budget) | Recorded in `failures`. Retrieval still runs if planned | 2 to 4 | `partial` |
| Retriever missing (Postgres down) or raising | Recorded in `failures`. SQL knowledge context falls back to all chunks | no extra | `partial`, or `error` with no evidence |
| Filtered review search returns nothing | One unfiltered retry and a note | 0 extra | `answered` |
| No evidence | No answer call. With failures, a canned "tools failed" message; without, a canned "no data found" message | 1 to 3 | `error` with failures, else `unanswerable` |
| Answer `LLMError`, bad JSON or call cap used up | `fallback_answer`: SQL notes and up to 10 rows, up to 5 review quotes, knowledge titles, all with refs | no extra | `partial` |
| Answer says `insufficient: true` | Kept | no extra | `partial` with evidence, else `unanswerable` |
| Unexpected exception in the graph | Caught in `Agent.ask` | any | `error` |
| Langfuse down at start-up | The `LANGFUSE_PROBE_TIMEOUT_SECONDS` (0.5 s) probe turns tracing off with one warning | 0 | unchanged |
| Gemini 429 | Waits the suggested `retryDelay`, else backs off from `LLM_RETRY_429_BASE_SECONDS` (2 s). A wait over `LLM_MAX_BACKOFF_SECONDS` (60 s), usually a used-up daily quota, fails at once | 1 attempt; retries not counted | `error` if the planner fails |
| Gemini 5xx or read timeout | 5xx backs off from `LLM_RETRY_5XX_BASE_SECONDS` (0.5 s), up to `LLM_MAX_RETRIES` (3). Timeouts are not retried unless `LLM_RETRY_TIMEOUTS` is true, because a retry may double a 60 s wait and spend quota twice | same | same |
| DuckDB locked by ingestion | Structured `execution` error | 2 to 4 | `partial` |
| Cold start | The first search loads the models and took 9.3 s in a profile. Warm-up hides this at API start | 0 | unchanged |

`Agent.ask` never raises. The API still maps an unexpected exception to HTTP 500.

Limit: not every row was exercised live. 429 and 5xx rows appeared in eval runs. Tests use fakes
for the rest, so real Postgres-down and DuckDB-locked behaviour is not verified live.

## 10. State and concurrency

- One uvicorn worker. The API serialises `agent.ask` with a `threading.Lock`
  ([ADR-0012](decisions/0012-single-process-api-localhost.md)). Two questions never run at the
  same time.
- Reason: the retriever's psycopg connection and the MPS models are not thread-safe.
- Per-question state lives in a `RunContext` passed through LangGraph's `context`: the LLM, the
  budget, the tracer, the run id and the tools. Nothing per-question is stored on shared
  objects. A new `CallBudget` is made for every question.
- The graph has no checkpointer. The caller owns the conversation history and sends the last
  turns with each request ([ADR-0011](decisions/0011-caller-owned-history.md)). Streamlit
  keeps it in `session_state`.
- With `AGENT_WARMUP=true`, a daemon thread builds the agent at start-up under the same lock and
  loads the embedder and reranker. `GET /health` reports `warmup` as `pending`, `done`,
  `failed` or `disabled`. A question during warm-up waits for the lock.
- The SQL executor opens a fresh read-only DuckDB connection per query, so it needs no lock.

Limits: throughput is one question at a time, and a slow question blocks the next. Several
uvicorn workers would load the models several times and are not supported.

## 11. Observability

Tracing is off by default (`TRACING=none`). With `TRACING=langfuse` or `--tracing langfuse`,
each question becomes one trace on the local Langfuse (Python SDK v4, server v3; see
[ADR-0013](decisions/0013-langfuse-sdk-v4-server-v3.md)).

| Agent event | Langfuse object |
|---|---|
| `start_run` | Root observation `ask`. The trace id equals the agent's `run_id` |
| Each node | Child span. Types: `plan` and `answer` chain, `sql` tool, `retrieve` retriever, `check` guardrail, `finish` span |
| LLM call | Generation named `<node>.llm`, with model, token usage, latency, retry count, reasons and wait time |
| `end_run` | Root output and metadata (route, status, call and token totals, elapsed time, warnings). Route and status tags go on a zero-length `result` child span |

- Each node span carries a `detail` field: the plan, the SQL text and row count, the retrieval
  queries and citations, and the check results. It holds no row values.
- Tags: `agent`, one of `cli`, `api` or `eval`, `route:<route>` and `status:<status>`. Eval runs
  also add `case:<id>` and `run:<run name>`, and the run name is the session.
- Because the trace id is the `run_id`, `eval_ragas.py --push-scores` can attach `ragas_*`
  scores later from a stored log. `eval_agent.py` attaches `eval_passed` and the `*_ok` checks.

Tracing cannot block or break an answer:
- Children are created from an explicit parent, not the current-span context, so it is safe with
  LangGraph threads and FastAPI. Span creation only enqueues; a background thread exports.
- Every tracer method swallows and logs its exceptions. The agent holds a `safe_tracer`.
- Flush and shutdown are bounded (`LANGFUSE_SHUTDOWN_TIMEOUT_SECONDS`, 5), and a start-up probe
  disables tracing when Langfuse is unreachable.

Limits: if the process exits before the bounded flush, the last spans can be lost.
`TRACING_CAPTURE_CONTENT=true` stores prompts and review text in the local Langfuse.

## 12. Configuration

Every setting is an env var on `Settings` in `src/warehouse_agent/config.py` and is documented in
`.env.example`. Defaults below are the code defaults.

| Setting | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini` or `anthropic` |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Answer, plan and SQL model |
| `RETRIEVAL_MODE` | `vector` | `vector`, `bm25` or `hybrid` |
| `RERANK_ENABLED` | true | Cross-encoder rerank |
| `SQL_MAX_ROWS` | 200 | Forced `LIMIT` ceiling |
| `SQL_MAX_REPAIRS` | 1 | Extra calls to repair failed SQL |
| `SQL_CONTEXT_CHUNKS` | 4 | Knowledge chunks in the SQL prompt |
| `AGENT_MAX_LLM_CALLS` | 4 | Hard cap per question |
| `AGENT_HISTORY_TURNS` | 3 | Turns the planner sees |
| `AGENT_WARMUP` | true | Pre-load local models at start-up |
| `GEMINI_FALLBACK_MODELS` | `gemini-3.1-flash-lite` | Tried at once, with no wait, on 429 or 5xx |
| `LLM_HEDGE_AFTER_SECONDS` | 2 | Backup request for a slow agent call (0 = off) |
| `TRACING` | `none` | `none` or `langfuse` |
| `TRACING_CAPTURE_CONTENT` | true | Send prompts and answers to Langfuse |
| `EVAL_JUDGE_MODEL` | `gemma-4-31b-it` | RAGAS-style judge |
| `USD_PER_BRL` | 0.18 | Fixed rate the chat uses to show money in USD |
| `TRANSLATE_REVIEWS` | true | Show cited reviews in English in the chat |
| `TRANSLATE_MODEL` | `gemini-3.5-flash-lite` | Review translation model |
| `TRANSLATE_PREFETCH` | true | Start translating as soon as `/ask` answers |

Limit: a subset. `.env.example` and `config.py` are the full list.

## 13. Known limits

- One question at a time, no authentication, local use only.
- USD amounts use one fixed rate, not the rate on each order's date. Amounts written without
  two decimals (such as "R$13 million") stay in BRL. Raw SQL tables in the chat stay in BRL.
- Review translations come from an LLM and are not checked. The Portuguese original is always
  shown below them.
- Free-tier quotas. The daily limit for `gemini-3.5-flash-lite` is unknown. The limit for
  `gemini-3.5-flash` is 20 requests per day, which is why the default is the lite model.
- A wrong `none` route cannot be corrected: the graph never returns to the planner. One SQL
  query per question.
- The number check is a heuristic and runs on SQL numbers only. There is no verifier LLM call.
- BM25 is weak across English and Portuguese. The Anthropic path has never been run live.
- Golden sets are small (25 + 8 retrieval, 20 SQL, 20 agent), written by the plan author. All
  runs are single runs of nondeterministic models.

Evidence and failure analysis: [results.md](results.md) section 10.
