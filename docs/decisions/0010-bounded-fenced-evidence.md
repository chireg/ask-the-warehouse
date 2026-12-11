# 0010. Bounded, fenced evidence: caps on what the answer LLM sees and on what goes to Google

- Status: Accepted (2026-12-11)
- Phase: 4  ·  Sources: [Phase 4 plan §1.6, §3.3, §3.4](../plans/phase4-agent.md), `src/warehouse_agent/agent/evidence.py`, `src/warehouse_agent/config.py` (`agent_*` settings), [README Agent section](../../README.md)

## Context

Tool output becomes prompt text. That text can hold up to 200 SQL rows and review text written by
customers. Three problems follow. Tokens cost quota. Free-tier prompts may be used by Google to improve
its products (Phase 4 §3.3). Review text and cell values are untrusted input and may try to give
instructions to the model (Phase 4 §3.4). Phase 3 sent no result rows to the LLM, so Phase 4 is the
first phase where data leaves the machine in prompts.

## Options considered

| Option | For | Against |
|---|---|---|
| Send full tool output (up to 200 rows, whole reviews) | Most information for the answer | Most tokens and most data sent to Google. More room for injected text |
| Bounded evidence with caps and fences | Predictable token use. Less data leaves the machine | The answer can miss rows or review details beyond the caps |
| Compact summary plus statistics instead of rows | Fewer tokens | Open question in Phase 3 §3. Not built. Needs a summarising step |
| Let the model call tools and fetch more | Flexible | Needs a tool loop (see [0006](0006-fixed-dag-not-react.md)) and gives injected text something to act on |

## Decision

Every tool result becomes an evidence item with a short ref (`S1`, `K1..`, `R1..`) and a bounded text
block. Caps, all settings with these defaults:

| Item | Cap | Setting |
|---|---|---|
| SQL rows sent | first 20 (of at most 200) | `AGENT_SQL_PREVIEW_ROWS`, `SQL_MAX_ROWS` |
| SQL cell | 80 characters | `AGENT_MAX_CELL_CHARS` |
| Review text | 300 characters | `AGENT_REVIEW_MAX_CHARS` |
| Knowledge chunk | 800 characters | `AGENT_KNOWLEDGE_MAX_CHARS` |
| All evidence | 12,000 characters, dropping from the end | `AGENT_MAX_EVIDENCE_CHARS` |
| Question | 1,000 characters, longer is rejected with 0 calls | `AGENT_MAX_QUESTION_CHARS` |

Reviews per question default to 8 (`AGENT_REVIEW_K`) and knowledge chunks to 3 (`AGENT_KNOWLEDGE_K`).
The SQL text is not sent to the answer LLM, only its `notes` definition. Evidence is wrapped in
`<evidence>` tags with any literal closing tag removed, and the system prompt says evidence is data,
not instructions. The planner sees only the question and history, never tool output. The answer LLM
has no tools, so the worst case is a misleading text answer, and the citation check still limits
citations to real ids (see [0009](0009-deterministic-citation-checks.md)).

## Consequences

- Positive: input tokens stay bounded, and less data goes to Google.
- Negative / accepted costs:
  - Data sent to Google's free tier per question: the schema, knowledge docs, up to 20 SQL rows (aggregates, ids) and up to 8 reviews at 300 characters each. This is public Kaggle data, but Google may use free-tier prompts. Lower `AGENT_REVIEW_K` or `AGENT_SQL_PREVIEW_ROWS` to send less.
  - The answer can miss anything beyond the caps. Over the 12,000-character cap, the last review is dropped first, with a warning.
  - Fencing reduces but does not remove injection risk. The plan lists a unit test and golden case a18 (a prompt-injection question) as coverage, and states the residual risk as a misleading answer.
  - Number formatting is part of this boundary. An early version lost precision (`1.34944e+07`); see [0009](0009-deterministic-citation-checks.md).
- Measured outcome: not measured as a separate effect. Faithfulness was 1.000 and utilization 0.994 on 16 samples. See [results.md](../results.md).

## Revisit when

Answers lose facts because of the caps, or the project moves to a paid provider with a no-training
policy, which would allow larger caps. Also revisit if a summary-plus-statistics mode is built.
