# 0014. In-house RAGAS-lite judge instead of the `ragas` library

- Status: Accepted (2026-12-11)
- Phase: 6  ·  Sources: [Phase 6 plan §0 (RAGAS), §1.5, §3 Q2 and Q3](../plans/phase6-observability-eval.md), [PROGRESS §3a](../PROGRESS.md), `src/warehouse_agent/judge/`

## Context

Phase 6 needed answer-quality scores: faithfulness, answer relevancy, context utilization and
context recall. The Phase 6 plan counted the calls of `ragas` 0.4.4 from its source: about 13
to 15 judge calls per sample (faithfulness 2, answer relevancy 3, one precision call per
context, recall 1). For the 16 eligible questions that is about 210 to 240 calls. The free-tier
daily quotas are small (PROGRESS §6). `ragas` also needs langchain, langchain-community,
langchain-openai, openai, instructor, datasets (pyarrow, pandas), tiktoken, networkx and
scikit-network. Its API broke at 0.1, 0.2 and 0.4.

## Options considered

| Option | For | Against |
|---|---|---|
| Use `ragas` 0.4.4 | Reference implementation. | About 13 to 15 calls per sample, about 210 to 240 for 16 samples. Many new dependencies. Unstable API. Needs adapters for our budget, cache, 429 handling and `FakeLLM`. |
| In-house judge in `src/warehouse_agent/judge/` | 2 calls per sample, 32 for 16 samples. No new dependencies. Uses our budget, cache and `FakeLLM`. | Not the reference code. Claims and verdicts are batched (a known simplification). |
| Skip answer-quality scoring | 0 calls. | No measure of grounding beyond the deterministic checks ([ADR-0009](0009-deterministic-citation-checks.md)). |

## Decision

Implement the RAGAS metric definitions in a small in-house judge. It makes 2 LLM calls per
sample. Answer relevancy uses the local e5 embedder, so it costs no extra call. Results are
cached by a hash of model, prompt version and prompt.

## Consequences

- Positive: 2 calls per sample against about 13 to 15. A re-run or a resume after a 429 costs
  0 calls for cached parts. No new dependency tree.
- Negative / accepted costs: faithfulness extracts and verifies claims in one call, where
  `ragas` uses two. The scores are therefore not directly comparable with published `ragas`
  numbers. The judge was not calibrated against human labels or against the real `ragas`
  (Phase 7 plan §1.6). A comparison on 2 samples, about 28 calls, is listed as an optional next
  step and was not run.
- Measured outcome: 16 samples, faithfulness 1.000, answer relevancy 0.879, context utilization
  0.994, context recall 1.000 (n=13) (PROGRESS §3a, T12). See [results.md](../results.md).
  The final run needed 5 new calls and had 27 cache hits (derived from `eval/results/phase6/ragas-p6-final.jsonl`; see [results.md](../results.md)).

## Revisit when

A published `ragas` number must be matched, or `ragas` becomes cheap in calls and stable in API.
Run the 2-sample comparison first to measure agreement.
