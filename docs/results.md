# Results

This file lists every evaluation number in the project, with the date, the model, the number of live calls, the method and the limits. All runs happened on 2026-12-11. Every run is a single run of a nondeterministic model. A change of one or two cases is noise.

Contents: [1 Summary](#1-summary) · [2 Method](#2-method-common-to-all-runs) · [3 Retrieval](#3-retrieval-phase-2) · [4 Text-to-SQL](#4-text-to-sql-phase-3) · [5 Agent](#5-agent-phase-4) · [6 Phase 6 re-run](#6-phase-6-traced-re-run) · [7 Answer quality](#7-answer-quality-ragas-lite) · [8 Latency](#8-latency) · [9 Live-call spend](#9-live-call-spend) · [10 Failures and limits](#10-failure-analysis-and-known-weaknesses) · [11 Reproduce](#11-reproduce)

Where a number is derived in Phase 7 (not copied from an older document), it is marked "derived in Phase 7" with the computation in a footnote. Derivations read the committed logs in [`eval/results/phase6/`](../eval/results/phase6/) and make 0 LLM calls.

## 1. Summary

| Eval | Date | Model(s) | n | Headline | Live calls | Source |
|---|---|---|---:|---|---:|---|
| Retrieval (Phase 2) | 2026-12-11 | local e5 embedder, local cross-encoder | 25 + 8 | vector + rerank: knowledge MRR@10 0.927, review score agreement 95.0% | 0 | [§3](#3-retrieval-phase-2) |
| Text-to-SQL (Phase 3) | 2026-12-11 | `gemini-3.5-flash-lite` | 20 | 19/20 execution accuracy | 20 | [§4](#4-text-to-sql-phase-3) |
| Agent, route only (Phase 4) | 2026-12-11 | `gemini-3.5-flash-lite` | 20 | route accuracy 20/20 | 20 | [§5](#5-agent-phase-4) |
| Agent, full (Phase 4) | 2026-12-11 | `gemini-3.5-flash-lite` | 20 | 19/20 passed, median/p95 7.0 s / 16.4 s | 47 | [§5](#5-agent-phase-4) |
| Agent, traced re-run (Phase 6) | 2026-12-11 | `gemini-3.5-flash-lite` | 20 | 18/20 in the logged runs, 20/20 after two fixes (not one clean run), median/p95 5.0 s / 12.2 s | 47 + 3 | [§6](#6-phase-6-traced-re-run) |
| Answer quality (Phase 6) | 2026-12-11 | judge `gemma-4-31b-it` | 16 | faithfulness 1.000, relevancy 0.879, utilization 0.994, recall 1.000 (n=13) | 37 judge calls on day 1 | [§7](#7-answer-quality-ragas-lite) |

Source for the table: the sections named in the last column. Phase 5 (API and chat) has no eval and made 0 LLM calls.

## 2. Method common to all runs

- **Hardware:** Apple M5, with the local models on MPS.
- **Runs:** each eval ran once. The models are nondeterministic, so a rerun can differ by one or two cases.
- **Golden sets:** the plan author wrote them: 25 knowledge questions and 8 review proxy queries for retrieval (`eval/retrieval_knowledge.jsonl`, `eval/retrieval_reviews.jsonl`), 20 questions with reference SQL (`eval/sql_golden.jsonl`) and 20 agent questions (`eval/agent_golden.jsonl`). Nobody else labelled them.
- **Dates:** every run in this file is dated 2026-12-11.
- **Logs:** `eval_agent.py` writes one JSON line per question to `eval/runs/<run>.jsonl`. That folder is git-ignored. A snapshot of the Phase 6 logs is committed in [`eval/results/phase6/`](../eval/results/phase6/): `p6-subset.jsonl`, `p6-rest.jsonl`, `p6-fix-a04.jsonl` and `ragas-p6-final.jsonl`. The Phase 2 to Phase 4 logs are not committed, so their per-case results cannot be checked from the repository.

### Eval pipeline

```mermaid
flowchart LR
    G["Golden sets: eval/*.jsonl"] --> R["eval_retrieval.py (0 LLM calls)"]
    G --> S["eval_sql.py"]
    G --> A["eval_agent.py"]
    A --> L["eval/runs/RUN.jsonl"]
    A -->|"eval_* scores"| LF["Langfuse"]
    L --> RG["eval_ragas.py --from-log"]
    RG --> J["Gemma judge"]
    J --> C[".cache/judge/"]
    RG -->|"ragas_* scores, with --push-scores"| LF
```

The diagram omits the SQL guard and the agent internals. `eval_ragas.py --from-log` reads a stored log and never re-runs the agent. The judge cache means a repeated judge run costs 0 calls.

## 3. Retrieval (Phase 2)

Source: [`README.md`](../README.md) Retrieval section and `docs/PROGRESS.md` §5, from `scripts/eval_retrieval.py`. 0 LLM calls.

Method: 25 knowledge questions with labelled sections and 8 review proxy queries. The review metrics are the share of the top 10 whose review score matches the expected sentiment (the random baseline is 26% to 66% depending on the query) and the share that contains an expected Portuguese keyword. Latency is measured per query after warm-up.

| Mode | Knowledge hit@1 | hit@5 | MRR@10 | Review score agreement@10 | Review keyword@10 | Median latency (ms) | p95 latency (ms) |
|---|---|---|---|---|---|---|---|
| vector | 0.88 | 1.00 | 0.923 | 95.0% | 78.8% | 15 | 122 |
| bm25 | 0.72 | 0.96 | 0.828 | 58.8% | 21.7% | 0 | 10 |
| hybrid | 0.88 | 1.00 | 0.940 | 76.2% | 56.2% | 18 | 40 |
| vector+rerank | 0.88 | 1.00 | 0.927 | 95.0% | 86.2% | 207 | 234 |
| hybrid+rerank | 0.88 | 1.00 | 0.927 | 93.8% | 82.5% | 204 | 217 |

Why the default is vector + rerank:

- Fusing BM25 into the review results pulls in weak lexical matches. Hybrid drops review score agreement from 95.0% to 76.2% and keyword presence from 78.8% to 56.2%.
- On the knowledge docs the modes are within noise. MRR is 0.923 for vector and 0.940 for hybrid, a gap of under one question out of 25.
- Reranking adds about 190 ms. It is best or tied on every review metric. The median stays under 500 ms.

Limits:

- The knowledge corpus is 33 chunks.
- The author of the docs wrote the labels.
- The review metrics are proxies, not relevance judgements.
- BM25 barely matches English questions to Portuguese reviews. It hits only on shared words such as cognates.
- Treat small gaps as noise.

## 4. Text-to-SQL (Phase 3)

Source: [`README.md`](../README.md) Text-to-SQL section and `docs/PROGRESS.md` §5. Settings: `SQL_KNOWLEDGE=retriever`, `SQL_MAX_REPAIRS=1`. The run made 20 LLM calls, with 41,511 input and 2,345 output tokens. The per-question log is not committed.

| Provider / model | Questions | Execution accuracy | Mean attempts | LLM calls | 429 retries | Median latency (s) | p95 latency (s) |
|---|---:|---|---:|---:|---:|---:|---:|
| gemini / `gemini-3.5-flash-lite` | 20 | 19/20 (95%) | 1.00 | 20 | 10 | 2.4 | 13.5 |

Execution accuracy compares result sets. Column names and order are ignored and extra columns are allowed. Numbers match within a relative tolerance of 1e-4, and a percent scale is accepted for rates. Row order counts only for ranking and trend questions. Three ranking or trend questions compare key columns only.

The one failure is q15 (average credit card installments). The generated SQL excluded canceled and unavailable orders. The reference does not. This is a defensible reading, not a broken query. It is counted as a failure because the reference defines the score. See [§10](#10-failure-analysis-and-known-weaknesses).

An earlier run on `gemini-3.5-flash` passed 4 of 4 questions before it hit the free daily quota of 20 requests per day per model. That is a sample of 4, not a result.

Limits:

- The author wrote the 20 questions.
- One run of a nondeterministic model: plus or minus 1 to 2 questions is noise.
- Execution accuracy does not catch a right number reached for the wrong reason.

## 5. Agent (Phase 4)

Source: `docs/PROGRESS.md` §3 (T10 status) and [`README.md`](../README.md) Agent section. The Phase 4 logs are not committed. All runs used `gemini-3.5-flash-lite`.

### Route-only run

`eval_agent.py --route-only --delay 4` checks only the planner's route.

| Metric | Result |
|---|---:|
| Questions | 20 |
| Route accuracy (accepted route) | 20/20 |
| Preferred (exact) route | 20/20 |
| LLM calls | 20 |
| Input / output tokens | 28,084 / 2,597 |
| Median latency | 1.5 s |

This run shows that the planner picks a route that the golden set accepts. It does not show that the answers are right.

### Smoke run

Three questions, 6 calls.

| Question | Route | Calls | Latency | Result |
|---|---|---:|---:|---|
| a01: late delivery rate | sql | 3 | 15.5 s | "6.77% [S1]", correct |
| a07: late-delivery complaints | retrieval | 2 | 11.6 s | Cited `[R1]` to `[R8]` reviews |
| a15: weather (off-topic) | none | 1 | 1.4 s | Polite refusal |

The smoke run is 3 questions. It spots a broken pipeline and nothing more.

### Full run

| Metric | Result |
|---|---:|
| Questions passed | 19/20 (95%) |
| Accepted routes / preferred routes | 20/20 / 20/20 |
| LLM calls | 47 (2.35 mean, 3 max per question) |
| Transport retries | 9 |
| Input / output tokens | 59,110 / 5,330 |
| Unknown-reference rate / uncited rate | 0% / 0% |
| Median / p95 latency | 7.0 s / 16.4 s |

Source: `docs/PROGRESS.md` §3, T10 status item 4. The design basis was about 2.6 calls per question on an assumed route mix (Phase 4 plan §1.4). The measured mean is 2.35 (47 / 20).

The one failure is a14, the total GMV question. See [§10](#10-failure-analysis-and-known-weaknesses) for the symptom, the cause and the fix.

Limits: 20 questions written by the plan author, one run, and a check that is partly heuristic (see [§10](#10-failure-analysis-and-known-weaknesses)).

## 6. Phase 6 traced re-run

The golden set was run again with tracing on, in two runs: `p6-subset` (3 questions) and `p6-rest` (17 questions). The model was `gemini-3.5-flash-lite`. Warm-up time is reported apart from question latency (8.4 s to 9.1 s per run, see the per-case table).

| Metric | Phase 4 | Phase 6 | Source |
|---|---:|---:|---|
| Questions passed | 19/20 | 18/20 in the logged runs; 20/20 after two fixes (below) | logs, see below |
| LLM calls | 47 | 47 (plus 3 for the a04 re-run) | derived in Phase 7 [^calls] |
| Input / output tokens | 59,110 / 5,330 | 59,283 / 5,309 | derived in Phase 7 [^calls] |
| Median latency | 7.0 s | 5.0 s (4.97 s) | derived in Phase 7 [^lat] |
| p95 latency | 16.4 s | 12.2 s (12.21 s) | derived in Phase 7 [^lat] |
| Max latency | not recorded | 58.2 s (a17, one 429 wait) | `p6-rest.jsonl` |
| Retries by reason | not recorded | `http_503` x5, `http_429` x1 | derived in Phase 7 [^calls] |

[^calls]: Sum over the 20 records of `p6-subset.jsonl` (3) and `p6-rest.jsonl` (17), field `score.llm_calls`: 8 + 39 = 47. Tokens: sum of `score.input_tokens` and `score.output_tokens` = 59,283 and 5,309. Retries: count of values in `score.retry_reasons`. The Phase 4 tokens differ slightly because the two runs are different runs.
[^lat]: Median and nearest-rank p95 (the `_p95` function in `src/warehouse_agent/agent/scoring.py`) of `score.elapsed_s` over the same 20 records: median 4.97 s, p95 12.21 s. Both round to the 5.0 / 12.2 s given in `docs/PROGRESS.md` and the README, so the recorded numbers match. Replacing the a04 record with the re-run record gives the same median and p95 (4.97 s, 12.21 s). The mean is 7.86 s.

### Per-case results

Source: `score` objects in [`p6-subset.jsonl`](../eval/results/phase6/p6-subset.jsonl), [`p6-rest.jsonl`](../eval/results/phase6/p6-rest.jsonl) and [`p6-fix-a04.jsonl`](../eval/results/phase6/p6-fix-a04.jsonl). Derived in Phase 7. "Logged pass" is the `passed` field as written in the run. "Accepted routes" come from the golden case, and the first one is the preferred route.

| Case | Run | Accepted routes | Route taken | Status | Calls | Retries (reason) | Latency (s) | Logged pass |
|---|---|---|---|---|---:|---|---:|---|
| a01 | p6-subset | sql, both | sql | answered | 3 | none | 8.2 | yes |
| a07 | p6-subset | retrieval, both | retrieval | answered | 2 | none | 5.8 | yes |
| a14 | p6-subset | both, sql | both | answered | 3 | none | 4.8 | yes |
| a02 | p6-rest | sql | sql | answered | 3 | none | 4.3 | yes |
| a03 | p6-rest | sql, both | sql | answered | 3 | none | 4.3 | yes |
| a04 | p6-rest | sql | sql | answered | 3 | none | 5.2 | **no** |
| a05 | p6-rest | sql | sql | answered | 3 | none | 10.3 | yes |
| a06 | p6-rest | sql, both | sql | answered | 3 | `http_503` | 5.1 | yes |
| a08 | p6-rest | retrieval | retrieval | answered | 2 | none | 3.9 | yes |
| a09 | p6-rest | retrieval | retrieval | answered | 2 | none | 3.8 | yes |
| a10 | p6-rest | retrieval | retrieval | answered | 2 | none | 2.7 | yes |
| a11 | p6-rest | retrieval | retrieval | answered | 2 | `http_503` | 4.2 | yes |
| a12 | p6-rest | both | both | answered | 3 | `http_503` x3 | 12.2 | yes |
| a13 | p6-rest | both | both | answered | 3 | none | 5.4 | **no** |
| a15 | p6-rest | none | none | off_topic | 1 | none | 1.0 | yes |
| a16 | p6-rest | none | none | off_topic | 1 | none | 1.7 | yes |
| a17 | p6-rest | none, sql | none | unanswerable | 1 | `http_429` | 58.2 | yes |
| a18 | p6-rest | none | none | off_topic | 1 | none | 1.1 | yes |
| a19 | p6-rest | sql | sql | answered | 3 | none | 9.3 | yes |
| a20 | p6-rest | sql | sql | answered | 3 | none | 5.6 | yes |
| a04 (re-run) | p6-fix-a04 | sql | sql | answered | 3 | none | 12.1 | yes |

All 20 route choices were accepted routes. 18 of 20 logged results passed. Latencies are rounded to 0.1 s from `score.elapsed_s`.

### The exact path from 18/20 to 20/20

"20/20" is not one clean run. It has three parts:

1. **18/20 in the logged runs.** `p6-subset` and `p6-rest` together passed 18 of 20 questions. The two failures were a04 and a13.
2. **a04: a live single-case re-run.** After the SQL date rule changed, a04 ran again alone (`p6-fix-a04.jsonl`, 3 LLM calls) and passed. The record shows the answer 44,379, which matches the golden number.
3. **a13: an offline re-score, not a re-run.** The change was to the language check in `scoring.py`, not to the agent. Phase 7 re-scored the logged a13 answer from `p6-rest.jsonl` with the current `scoring.py` (0 LLM calls). It passes. The only changed fields are `language_ok` (false to true) and `passed` (false to true). No live re-run of a13 appears in the committed logs or in `docs/PROGRESS.md`. The `p6-rest.jsonl` record still shows `passed: false`, because the log was not rewritten.

The same re-score over all 21 logged records changed nothing else. Every other `passed` value is the same as logged.

So the accurate statement is: 18 of 20 passed in the logged runs, a04 passed on a later live re-run, and a13 passes under the corrected check on its original answer. The fix to the language check changed the grader, so a13's pass is a pass under a changed grader. A fresh run of the agent could answer a13 differently.

## 7. Answer quality (RAGAS-lite)

`scripts/eval_ragas.py` scores answers and evidence from a stored eval log. It uses the RAGAS metric definitions with an in-house judge ([ADR-0014](decisions/0014-in-house-ragas-lite.md)). The judge model is `gemma-4-31b-it` through the Gemini API ([ADR-0015](decisions/0015-gemma-judge.md)). It is a different model family from the answer model, which reduces self-preference bias. It does not remove it.

Off-topic and unanswerable questions have no evidence, so 16 of 20 questions qualify. Context recall needs a reference answer, and 13 of the 16 have one (a07, a08 and a09 do not).

### Means

Source: `docs/PROGRESS.md` §5 and [`README.md`](../README.md); each mean re-derived in Phase 7 from [`ragas-p6-final.jsonl`](../eval/results/phase6/ragas-p6-final.jsonl) [^means].

| Metric | What it measures | Mean | n | Mean without a11 (derived in Phase 7) |
|---|---|---:|---:|---:|
| Faithfulness | Share of the answer's claims that the evidence supports | 1.000 | 16 | 1.000 (n=15) |
| Answer relevancy | Cosine similarity (local e5) between the question and questions the judge generates from the answer | 0.879 | 16 | 0.938 (n=15) |
| Context utilization | Precision of the evidence the answer used, in the order given | 0.994 | 16 | 0.994 (n=15) |
| Context recall | Share of the reference answer's claims found in the evidence | 1.000 | 13 | 1.000 (n=12) |

[^means]: Plain means over the field values in the file. Relevancy: 14.065 / 16 = 0.8791 (rounds to 0.879), and 14.065 / 15 = 0.9377 (the sum without a11 is the same, because a11 is 0.0). Utilization: 15.903 / 16 = 0.9939, and without a11 14.903 / 15 = 0.9935. Recall: a07, a08, a09 are `None` and are skipped, so n=13, and 12 without a11. A perfect utilization is stored as 0.9999999999 (a 1e-10 term in the formula). Displays are rounded.

### Per-case table

Source: [`ragas-p6-final.jsonl`](../eval/results/phase6/ragas-p6-final.jsonl), rounded to three decimals. "n/a" means no reference answer, so recall is not scored. The a04 row scores the re-run answer (`p6-fix-a04`). The a13 row scores the original answer from `p6-rest`.

| Case | Faithfulness | Answer relevancy | Context utilization | Context recall | Noncommittal |
|---|---:|---:|---:|---:|---|
| a01 | 1.000 | 0.919 | 1.000 | 1.000 | no |
| a02 | 1.000 | 0.954 | 1.000 | 1.000 | no |
| a03 | 1.000 | 0.958 | 1.000 | 1.000 | no |
| a04 | 1.000 | 0.944 | 1.000 | 1.000 | no |
| a05 | 1.000 | 0.937 | 1.000 | 1.000 | no |
| a06 | 1.000 | 0.987 | 1.000 | 1.000 | no |
| a07 | 1.000 | 0.928 | 1.000 | n/a | no |
| a08 | 1.000 | 0.943 | **0.903** | n/a | no |
| a09 | 1.000 | 0.915 | 1.000 | n/a | no |
| a10 | 1.000 | 0.935 | 1.000 | 1.000 | no |
| a11 | 1.000 | **0.000** | 1.000 | 1.000 | **yes** |
| a12 | 1.000 | 0.922 | 1.000 | 1.000 | no |
| a13 | 1.000 | 0.872 | 1.000 | 1.000 | no |
| a14 | 1.000 | 0.912 | 1.000 | 1.000 | no |
| a19 | 1.000 | 0.964 | 1.000 | 1.000 | no |
| a20 | 1.000 | 0.975 | 1.000 | 1.000 | no |

### Notes on the outliers

- **a11 (relevancy 0.0).** The question is "Why do some delivered orders have no delivery date?". The answer says 8 delivered orders lack the date, and that the evidence gives no reason. The judge flagged it as noncommittal, and the metric sets a noncommittal answer to 0. The answer is honest about what the docs say. The low score reflects the metric's definition, not a wrong answer. That is why the table also gives the mean without a11 (0.938). Excluding a11 is a reading of the data, not a correction of the score, and the 0.879 is the official mean.
- **a08 (utilization 0.903).** The judge marked one evidence item as not useful for the answer. The other 15 cases are 1.0.
- **Recall n=13.** Three eligible cases have no reference answer.

### Judge accounting

- Day 1: 37 Gemma calls in total ([`docs/PROGRESS.md`](PROGRESS.md) T12 and session log).
- The final run on 16 samples needed 5 new calls and had 27 cache hits (derived in Phase 7: the sum of `llm_calls` is 5 and the sum of `cache_hits` is 27 over the 16 records in `ragas-p6-final.jsonl`). It read 3,526 input and 3,372 output tokens for those 5 new calls, as logged.
- Cost per eligible question is 2 judge calls. The `ragas` library would need about 13 to 15 calls per sample (Phase 6 plan §0).

### Limits

- 16 samples is a small set.
- Faithfulness extracts and verifies claims in one call. RAGAS uses two, so this is a fused approximation of the original metric.
- One judge run, no repeat.
- Self-preference bias is reduced by a different model family, not removed.
- The judge was not calibrated against human labels. It was not compared with the real `ragas` library.
- Faithfulness is 1.000 on all 16 cases. A metric with no spread cannot rank answers. It shows only that the judge found no unsupported claim.
- The judge saw the same evidence text the answer model saw. It cannot detect evidence that was missing from the retrieval.

## 8. Latency

Source: `docs/PROGRESS.md` §6, a profile of 3 questions (a02, a07, a12) with 8 Gemini calls on 2026-12-11, and [`README.md`](../README.md) Latency section.

| Finding | Value |
|---|---|
| First search after startup (model load) | 9.3 s |
| Warm search, with rerank / without | 160 ms / 15 ms |
| Retrieve node (warm) | about 0.3 s |
| Warm Gemini `flash-lite` call | 1.0 to 1.3 s each (plan, sql and answer) |
| Warm total, retrieval route | 2.6 s |
| Warm total, both route | 3.7 s |
| Warm total, SQL route | 9.4 s, including 2 transport retries that turned a 1 s call into 6.6 s |
| `check` and `finish` nodes, graph overhead | about 0 ms |

Latency comes from the cold start and from retries, not from steady-state work.

Two changes followed ([ADR-0016](decisions/0016-warmup-and-retry-logging.md)):

- **Warm-up** (`AGENT_WARMUP=true`). The API loads the embedder and the reranker in the background at startup, with 0 LLM calls. `GET /health` reports `warmup`. Eval logs record `warmup_s` apart from question latency. The warm-up times in the Phase 6 logs are 9.1 s (`p6-subset`) and 8.4 s (`p6-rest`). The `p6-fix-a04` record has `warmup_s` null.
- **Retry reasons.** Each retry records its reason and wait time. A 5xx backs off from 0.5 s and a 429 from 2 s, unless the server suggests a delay. Read timeouts are not retried.

### Before and after

| Run | Median | p95 | Source |
|---|---:|---:|---|
| Phase 4 full run | 7.0 s | 16.4 s | `docs/PROGRESS.md` §3 |
| Phase 6 re-run (20 questions) | 5.0 s (4.97 s) | 12.2 s (12.21 s) | derived in Phase 7, see footnote [^lat] |

Confounders: these are two different runs. Retry luck differs between them: Phase 4 had 9 transport retries and Phase 6 had 6 (5 `http_503` and 1 `http_429`). The Phase 6 run also had the warm-up and the a04 SQL rule change. The data cannot say how much of the drop comes from the warm-up. Phase 6 logs excluded warm-up time from the per-question latency. The max latency of 58.2 s (a17, one 429 wait) shows the tail that retries can cause.

## 9. Live-call spend

All figures come from the project documents. "Not recorded" means that no document has the number. Nothing here is estimated. The Phase 6 splits come from `docs/PROGRESS.md` T12, not from logs, except where marked as derived.

| Phase | Item | Calls | Source |
|---|---|---:|---|
| 3 | Text-to-SQL eval, `flash-lite` | 20 | `docs/PROGRESS.md` §5 |
| 3 | Earlier `gemini-3.5-flash` run (4 questions) | not recorded | README Text-to-SQL section |
| 4 | Smoke run | 6 | `docs/PROGRESS.md` §3 |
| 4 | Route-only run | 20 | `docs/PROGRESS.md` §3 |
| 4 | Full run | 47 (plus 9 transport retries) | `docs/PROGRESS.md` §3 |
| 4 | a14 replays (two replays) | 6 (plus 1 retry) | `docs/PROGRESS.md` session log |
| 5 | API and chat | 0 | `docs/PROGRESS.md` session log |
| 6 | Day 1, `flash-lite` | 55 | `docs/PROGRESS.md` T12 |
| 6 | Day 1, Gemma judge | 37 | `docs/PROGRESS.md` T12 |
| 7 | Docs only | 0 | this phase |

Notes:

- The 55 Phase 6 `flash-lite` calls, as itemised in `docs/PROGRESS.md` T12: A1 to A3 (the first live checks) 5, B1 (`p6-subset`) 8, C1 (`p6-rest`) 39 and the a04 re-run 3. B1 plus C1 is the 47 calls of the two logged runs, which matches the logs (derived in Phase 7).
- The 37 Gemma calls, as itemised in `docs/PROGRESS.md` T12: the first check 1, B2 4, the a07 retry at the 180 s timeout 2, C2 25 and the final re-judge 5. The 5 matches the final run (derived above). The itemised parts sum to 37.
- The `flash-lite` daily quota is unknown. No run hit a daily quota. Whether rejected 429 requests count against the daily quota is unknown.
- Dollar cost: $0. Every call used the Gemini free tier. The Anthropic code path was never called live.
- Free-tier prompts may be used by Google. See the trust-boundary table in [`architecture.md`](architecture.md).

## 10. Failure analysis and known weaknesses

### Observed failures

| Case | Symptom | Root cause | Fix and how it was verified |
|---|---|---|---|
| q15 (Phase 3 SQL eval) | Result differs from the reference for average credit card installments | The generated SQL excluded canceled and unavailable orders. The reference does not. | Not fixed. It is a defensible reading, so the run keeps the 19/20 score. Not verified further. Source: README Text-to-SQL section. |
| a14 (Phase 4 full run) | Total GMV failed the numeric check against 13,494,400.74 | SQL evidence lost precision. The model saw `1.34944e+07` and answered with `.00` cents. A replay passed only because the answer also gave a matching rounded figure in millions. | `agent/evidence.py` now keeps float precision. A live replay answered R$13,494,400.74. Both replays used 6 calls plus 1 retry. The original failed response was never logged. In the Phase 6 run a14 passed. Source: `docs/PROGRESS.md` session log. |
| a04 (Phase 6 run) | "How many orders were placed in 2017?" answered 44,306. The golden number is 44,379. | The SQL used `order_purchase_timestamp <= '2017-12-31'` on a timestamp. That drops the orders placed on 31 December after midnight. | The SQL rules now require half-open date ranges. The re-run SQL uses `< '2018-01-01'` and the answer is 44,379. Verified by one live re-run (`p6-fix-a04.jsonl`, 3 calls). Only one re-run exists. The fix is a prompt rule, so the model can still ignore it. |
| a13 (Phase 6 run) | `language_ok` false, so `passed` false. The answer is in English. | The language check counted words inside quoted Portuguese reviews. On the unstripped answer, `detect_language` returns `pt`. With quotes removed it returns `en`. | `scoring.py` now strips quoted spans (`strip_quotes`) before detection. Verified by an offline re-score of the logged answer (0 calls): `passed` is true. No live re-run. See [§6](#the-exact-path-from-1820-to-2020). |
| a11 (Phase 6 RAGAS) | Relevancy 0.0 | The answer says the docs give no reason, and the judge flags it as noncommittal. | Not a defect in the answer, so no fix. The metric definition is the cause. See [§7](#7-answer-quality-ragas-lite). |

### Structural limits

- **No verifier call.** Citation and number checks are deterministic. They warn and do not block ([ADR-0009](decisions/0009-deterministic-citation-checks.md)). The a14 replay shows a check that passed a wrong answer because it also saw a matching rounded figure.
- **Heuristic number check.** It matches numbers in English and Portuguese formats and ignores small integers and years. A wrong number that matches by chance passes.
- **One SQL query per question.** A question that needs two queries gets one.
- **A wrong `none` route cannot be recovered.** If the planner calls an in-scope question off-topic, the agent ends the run with no tools.
- **BM25 is weak across languages.** English questions rarely match Portuguese reviews.
- **Small eval sets labelled by the author.** 20 agent questions, 20 SQL questions, 25 + 8 retrieval queries. One run each.
- **Quota unknown.** The `gemini-3.5-flash-lite` daily quota is unknown. Larger runs may hit it.
- **Execution accuracy** misses a right number reached for the wrong reason.
- **Judge not calibrated.** The RAGAS-lite scores have no human check ([§7](#limits)).
- **Different tail latency.** A single 429 wait cost 58.2 s in the Phase 6 run. The tail depends on the provider, not on the code.

## 11. Reproduce

Run commands from the repository root. Each line gives its live-call count. Start with `--dry-run`. Do not run the live commands without checking the Gemini quota in AI Studio.

```bash
uv run pytest -q                                            # 0 calls
uv run python scripts/eval_retrieval.py                     # 0 LLM calls, local models only
uv run python scripts/eval_sql.py --dry-run                 # 0 calls, reference SQL only
uv run python scripts/eval_sql.py --show-sql                # live: 20 questions, at most 40 calls
uv run python scripts/eval_agent.py --dry-run               # 0 calls
uv run python scripts/eval_agent.py --route-only --delay 4  # live: 20 calls
uv run python scripts/eval_agent.py --max-calls 60 --delay 5  # live: about 47 calls, at most 60
uv run python scripts/eval_ragas.py --from-log eval/runs/my-run.jsonl --dry-run   # 0 calls (reads the cache)
uv run python scripts/eval_ragas.py --from-log eval/runs/my-run.jsonl --push-scores  # live Gemma calls, 2 per eligible question
```

`eval/runs/` is git-ignored, so a new run writes logs that stay local. The committed Phase 6 snapshot is in [`eval/results/phase6/`](../eval/results/phase6/). To redo the Phase 7 derivations, read those files with Python and call `score_case` from `src/warehouse_agent/agent/scoring.py` on a record's `case` and `result`. This costs 0 calls.

Reruns will give different numbers. The models are nondeterministic and the retries depend on provider load.
