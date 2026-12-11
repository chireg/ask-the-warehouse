# 0011. Conversation history is owned by the caller; no server-side checkpointer

- Status: Accepted (2026-12-11)
- Phase: 4  ·  Sources: [Phase 4 plan §1.10](../plans/phase4-agent.md), [Phase 5 plan](../plans/phase5-web.md), [PROGRESS §3 user decisions](../PROGRESS.md), `src/warehouse_agent/api.py`, `scripts/chat.py`, `src/warehouse_agent/agent/prompts.py`, `src/warehouse_agent/agent/agent.py`

## Context

Follow-up questions ("How does that vary by state?") need earlier turns. The agent runs in one API
process behind a Streamlit chat (see [0012](0012-single-process-api-localhost.md)). Memory should
cost no extra LLM calls and little prompt space.

## Options considered

| Option | For | Against |
|---|---|---|
| Caller passes `history` on each `ask` | 0 extra calls. The agent and API stay stateless. No store to manage | The client must keep and send the history |
| LangGraph `InMemorySaver` keyed by `thread_id` | Server-side memory | State lives in the process and is lost on restart. Needs a thread id contract. Not needed for one local chat |
| Persistent store (database) | Survives restarts | More moving parts. Nothing in the plan asks for it |

## Decision

`Agent.ask(question, history)` takes a list of `Turn(question, answer)`. Only the planner sees the
history. It rewrites a follow-up into a standalone question and an English SQL question, at 0 extra
calls. The API accepts `history` in the request body, and the Streamlit chat keeps it in
`session_state` and sends the last `AGENT_HISTORY_TURNS` turns (default 3, `scripts/chat.py`). `Agent` keeps the same
number of turns and strips citation markers from the answers (`_clean_history`). The planner prompt
(`build_plan_prompt`) cuts each question to 300 characters and each answer to 400. The Phase 4 plan
estimated up to about 300 tokens for this; that figure is an estimate. The hard bound is 3 x
(300 + 400) = 2,100 characters. The user confirmed this choice, with no checkpointer (PROGRESS §3).

## Consequences

- Positive: no server state, no extra calls, and any client can use the agent. Concurrent users cannot leak history into each other, because there is none on the server.
- Negative / accepted costs:
  - The client must send history every time, and a malformed client can send wrong history.
  - Only 3 turns are kept, and long answers are cut to 400 characters. Older context is lost.
  - The answer step does not see the history, only the planner's rewritten question.
  - There is no memory across sessions or restarts.
- Measured outcome: one follow-up case in the golden set (a19, 1 history turn) is part of the 20-question runs. History was not evaluated on its own. See [results.md](../results.md).

## Revisit when

Several users or devices need the same conversation, or conversations must survive a restart. A
LangGraph `InMemorySaver` (or a persistent checkpointer) can then be added without changing node code
(Phase 4 §1.10).
