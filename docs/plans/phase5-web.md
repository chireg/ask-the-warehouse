# Phase 5 — FastAPI and Streamlit

Deliver a local browser chat over the Phase 4 agent. The API owns the expensive
resources and Streamlit owns each user's conversation. Both processes run on the
same host by default. Keep the CLI and the existing agent contract working.

## Wave 1

1. **API (Sol).** Implement `warehouse_agent.api:app` and an injectable app factory.
   Serve `GET /health` for process liveness and `POST /ask` accepting a question
   string and optional history of question/answer pairs. Reject malformed and
   blank requests. Apply the configured question length limit. Convert history
   to Turn objects and return the full AgentResult.to_dict() JSON. Preserve
   domain statuses including partial, clarify, and error. Give each process a
   lazily initialized agent, serialize initialization and asks, and close it on
   shutdown. Keep blocking calls off the event loop. Use fake-based tests for
   the request contract, history, failure, concurrent requests, and cleanup.
2. **UI (Sol).** Implement `scripts/chat.py` with Streamlit chat input and history
   in session_state. Call POST /ask only on submission. Send bounded prior
   turns, render the answer, cited evidence and SQL details from its response.
   Show relevant warnings or errors, support clearing the conversation, and
   preserve completed turns if the API is unreachable. Use httpx, configured
   api_base_url and api_timeout_seconds. Test the normal chat and failure paths
   without network access, preferably using Streamlit AppTest.
3. **Integration (Astra).** Add direct dependencies, settings, .env.example
   entries and install the locked environment. Document the two local launch
   commands, history, single-worker operation, cost and response contract.

## Wave 2

The owner approved the revised liquid-glass mockup. Use a translucent header and
composer over a locally bundled glass background, with the conversation on the
left and a separate Sources panel on the right. At narrow widths stack the panels
and link answers to their sources. Display the verified GMV example on first open,
label it as an example, and make subsequent questions use the real local API.

Review both implementations together and check their contract against real
AgentResult serialization. Run the full offline suite, smoke-test the local
apps without an LLM request, update README and docs/PROGRESS.md, and leave
Phase 4 and 5 changes uncommitted pending the owner's decision.
