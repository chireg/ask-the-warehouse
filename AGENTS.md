# Instructions for AI coding agents (Claude, ChatGPT/Codex, Gemini, others)

Read this file, then `docs/PROGRESS.md`, before doing anything. `docs/PROGRESS.md` is the single
source of truth for what is done, what is in progress and what comes next. Several models work on
this repo in turn, so the tracker must always reflect the real state.

## Hand-off protocol

1. At the start of a session: read `docs/PROGRESS.md`, run `git status` and `git log --oneline -5`,
   and run `uv run pytest -q`. Note in the tracker if reality differs from it.
2. While working: when a task changes state (started, done, blocked), update its row in
   `docs/PROGRESS.md` straight away, not only at the end. A session can end without warning.
3. Before stopping: add an entry to the session log at the bottom of `docs/PROGRESS.md`. Say what
   you did, what is half-done (with file names), and the exact next step.
4. Plans for each phase live in `docs/plans/phaseN-*.md`. Follow the plan's task list; record any
   deviation in the tracker.

## Project rules

- Python 3.12 managed by `uv`. Run everything with `uv run ...`. The src layout is `src/warehouse_agent/`.
- The repo path contains a space: `/Users/chiragjain/Claude projects/ask-the-warehouse`. Always
  quote it in shell commands.
- Every tunable setting is an env var on `Settings` in `src/warehouse_agent/config.py` and is
  documented in `.env.example`.
- Tests: `uv run pytest -q`. Tests never call a real LLM, never use the network and never load
  models. Use `FakeLLM` from `src/warehouse_agent/llm.py` and the fakes in `tests/agent_fakes.py`.
- **Cost:** the app is cost-sensitive. The default LLM is the Gemini free tier
  (`gemini-3.5-flash-lite`). Free daily quotas are small, so tell the user how many live calls a
  run will make before you make it. Prefer free, local options.
- **Never call the Anthropic API live.** The account has no credits. The code path exists but
  must only be tested with fakes.
- **Secrets:** never commit `.env` (it holds the Gemini API key). The GitHub repo
  (`chireg/ask-the-warehouse`) is public, so keep keys and account IDs out of every committed file.
- **Git:** commit and push to `main` only when the user explicitly says so. End commit messages
  with a co-author line for the model that wrote the code.
- **Workflow the user prefers for each phase:** a strong model writes a detailed plan to
  `docs/plans/`; cheaper models or subagents carry out its tasks in parallel waves; after each wave,
  the lead reviews and runs the full test suite; then the lead asks the user before committing.
