# 0006. The agent is a fixed plan-then-execute graph, not a ReAct tool loop

- Status: Accepted (2026-12-11)
- Phase: 4  ·  Sources: [Phase 4 plan §1.1, §1.3, §3.11](../plans/phase4-agent.md), [PROGRESS §3](../PROGRESS.md), `src/warehouse_agent/agent/graph.py`, [README Agent section](../../README.md)

## Context

The binding constraint is LLM calls, not code. The default model is the Gemini free tier, and the
`gemini-3.5-flash` free tier allows only 20 requests per day per model (PROGRESS §6). A ReAct loop
spends one call per tool decision, plus one call to write the answer. The SQL tool's own generation
call comes on top. The Phase 4 plan counts 3 to 5 calls for a "numbers plus why" question, and the
count has no upper bound in theory. The plan also notes that small models such as flash-lite are
weaker at multi-step tool loops than at one JSON classification. The agent needs a per-question
cost that is predictable and capped.

## Options considered

| Option | For | Against |
|---|---|---|
| ReAct loop with LangChain chat models and tool calling | Model chooses tools freely and can chain several | 3 to 5 calls per question, unbounded in theory. Calls can only be counted through callbacks, and cannot be stopped before they are sent. Weaker on flash-lite |
| Plain Python function (plan, then run tools, then answer) | No new dependency | Plan notes it "would also work", but the repo and README had already committed to LangGraph. No graph diagram, no per-step updates, no later path to a checkpointer |
| Fixed LangGraph graph: plan, then sql and/or retrieve, then answer, check, finish | 1 to 3 calls typical, at most 4 with one SQL repair. Cost is predictable. Graph documents itself through `draw_mermaid()` | Routing is decided once, up front. Adds dependencies |

## Decision

Use LangGraph as a small fixed graph whose nodes are plain Python functions. The planner makes one
structured JSON call and picks a route (`sql`, `retrieval`, `both`, `none`). Do not use LangChain chat
models or tool calling. LangGraph is imported only in `src/warehouse_agent/agent/graph.py`, so
removing it later touches one file.

Reasons for LangGraph over a plain function, from Phase 4 §1.1:

- the graph draws itself with `draw_mermaid()`;
- `stream(stream_mode="updates")` can give a UI per-step progress;
- `Runtime` context keeps per-question state (budget, tracer) out of shared objects, which matters for the API;
- a checkpointer can be added later.

Steps run in sequence: SQL first, then retrieval. Parallel runs would save about 200 ms against 2 to
10 s of LLM time (Phase 4 §1.3). They would also share one psycopg connection and the embedding
model across threads, and would block `bind_from_sql`.

## Consequences

- Positive: a question costs 1 to 3 calls typically, and the cap holds (see [0007](0007-llm-call-budget.md)). The call counting and tracing code is ours (see [0004](0004-own-llm-wrapper.md)).
- Negative / accepted costs:
  - New dependencies: `langchain-core`, `langgraph-checkpoint`, `langgraph-sdk`, `langgraph-prebuilt`, `xxhash` and `ormsgpack`, plus some import time. `langgraph-prebuilt` and `langgraph-sdk` are unused (Phase 4 §3.11).
  - LangSmith tracing stays off unless `LANGSMITH_TRACING=true` is set. The project never sets it.
  - A planner that wrongly picks `none` cannot be recovered. This is by design (Phase 4 §3.8).
  - One SQL query per question, so multi-part numeric questions depend on one query covering everything (Phase 4 §3.7).
  - A wrong route costs answer quality. The one cheap recovery is the SQL `not_answerable` fallback to retrieval.
- Measured outcome: route accuracy 20/20, preferred route 20/20, 47 LLM calls over 20 questions (2.35 mean, 3 max). See [results.md](../results.md).

## Revisit when

The planner's route errors start to matter in real use, or the quota stops binding and a model that
handles tool loops well becomes free. Also revisit if the graph needs a loop (for example,
multi-query SQL), which the fixed shape does not allow.
