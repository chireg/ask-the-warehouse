# 0018. Chat shows USD and English reviews as a display layer, translated by flash-lite with prefetch

- Status: Accepted (2026-12-11)
- Phase: 7 (user testing)  ·  Sources: [PROGRESS session log, 2026-12-11 entries on USD display and translation](../PROGRESS.md), `scripts/chat.py`, `src/warehouse_agent/translate.py`, `src/warehouse_agent/api.py`, `src/warehouse_agent/config.py`

## Context

While testing the chat, the user asked for two changes. Money should be shown in US dollars,
and cited customer reviews should be readable in English. The data is in BRL and the reviews
are in Portuguese. The agent may take numbers only from SQL evidence, and the number check
([0009](0009-deterministic-citation-checks.md)) flags any number that is not in the SQL result.
So a model-converted amount would be flagged. Reviews stay in Portuguese in the index on purpose
([0002](0002-local-multilingual-embeddings.md)).

Translating also costs a call, and the first choice, Gemma, was slow. In a live test on the same
8 reviews, `gemma-4-31b-it` took 51.4 s and `gemma-4-26b-a4b-it` took 44.9 s with invalid output.
`gemini-3.5-flash-lite` took 3.5 s, with 8 of 8 translated. Through the API, Gemma took 54 s for
8 reviews and timed out at 90 s for 4.

## Options considered

| Option | For | Against |
|---|---|---|
| Model writes USD in the answer | No new code | The number check flags the converted figure; the rate becomes model output |
| Chat converts R$ to US$ at a fixed rate (chosen) | Deterministic; checks, history and evals stay in BRL | One rate for 2016-2018 orders; only amounts with 2 decimals are converted |
| Translate with Gemma 31B and prefetch | Separate free quota | 45-90 s per batch; prefetch hides only reading time |
| Translate with flash-lite and prefetch (chosen) | About 3.5 s; usually ready when the sources open | 1 more call per answer from the answers' daily quota |
| Local MarianMT model | No calls, under 1 s | About 300 MB download; lower quality |
| Answer call also returns translations | No extra call | Changes the answer format and the evals |

## Decision

Both changes are display only, in the chat and in a separate API endpoint. The chat converts
every `R$` amount with `USD_PER_BRL` (default 0.18, a recent rate chosen by the user).
`POST /translate` sends the reviews an answer cites to `gemini-3.5-flash-lite` with minimal
thinking, in one batched call. The API starts this call in the background as soon as `/ask`
returns.

## Consequences

- Positive: answers, citations, number checks, chat history and evals are unchanged. Review text
  is fenced as data in the translation prompt.
- Positive: a review is translated once. The chat keeps translations for the conversation,
  keyed by review citation. The API keeps them in memory and on disk (`.cache/translate`), keyed
  by model, prompt version and text. A request for a text already being translated waits for
  that call. If that call fails, the waiting request tries once itself.
- Negative / accepted costs: 0 or 1 extra flash-lite call per answer. Translations are not
  checked, so the original is always shown below them. USD values do not reflect the exchange
  rate at the time of each order.
- Measured outcome: 3.5 s for 8 reviews with flash-lite, against 51.4 s with Gemma 31B (one
  live call each, not a benchmark).

## Revisit when

The flash-lite daily quota becomes the limit (switch to a local model), or historical USD
values are needed (convert in SQL with a per-date rate table).
