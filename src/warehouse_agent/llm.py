"""Thin LLM wrapper: one structured (JSON) completion per call, for Gemini or Anthropic.

This is our own wrapper, not LangChain chat models. Phase 3 needs exactly one operation,
so a one-method protocol is enough. The Anthropic SDK picks up Workload Identity
Federation from the environment, which is already wired and verified, while
langchain_anthropic's keyless support is unproven. We avoid the extra dependencies until
they are needed. Fake clients and `FakeLLM` keep tests off the network. Counting every
request and retry ourselves is a hard requirement on the free tier. Phase 4 may extend
this protocol (for example with tool calls) or adopt LangChain models.
"""

from __future__ import annotations

import json
import re
import logging
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Literal, Protocol

from warehouse_agent.config import Settings, get_settings

JSONSchema = dict[str, Any]

logger = logging.getLogger(__name__)

_ANTHROPIC_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    """A failed LLM call. `kind` says why, so callers can decide whether to retry.

    `retries`, `retry_reasons` and `retry_wait_ms` describe the retries that happened
    before the final failure, so they are not lost.
    """

    def __init__(
        self,
        kind: Literal["rate_limit", "auth", "refusal", "bad_output", "api", "config", "budget"],
        message: str,
        *,
        retries: int = 0,
        retry_reasons: Sequence[str] = (),
        retry_wait_ms: float = 0.0,
    ):
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.message = message
        self.retries = retries
        self.retry_reasons = tuple(retry_reasons)
        self.retry_wait_ms = retry_wait_ms


# "http_429" | "http_500" | "http_503" | "http_504" | "http_529" | "timeout" | "connection"
RetryReason = str


@dataclass(frozen=True)
class LLMResponse:
    text: str  # raw text (a JSON string when a schema was given)
    data: dict | None  # parsed JSON object when a schema was given and it parsed, else None
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None  # includes thinking tokens where reported
    # Retries done by our loop (429/5xx/connection), with their reasons and total wait.
    retries: int = 0
    retry_reasons: tuple[str, ...] = ()
    retry_wait_ms: float = 0.0


class LLM(Protocol):
    name: str

    def complete(
        self,
        system: str,
        prompt: str,
        *,
        schema: JSONSchema | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse: ...


def _parse_json(text: str, *, tolerant: bool = False) -> dict | None:
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        if not tolerant:
            return None
        data = _extract_json_object(text)
    return data if isinstance(data, dict) else None


def _extract_json_object(text: str) -> dict | None:
    """Strip ```json fences and take the first balanced {...} object, if it parses."""
    if not isinstance(text, str):
        return None
    text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        data = json.loads(text[start : i + 1])
                    except ValueError:
                        break
                    return data if isinstance(data, dict) else None
        start = text.find("{", start + 1)
    return None


def _retry_delay(exc: Any, attempt: int, max_backoff: float, base: float = 2.0) -> float:
    """Server-suggested wait (RetryInfo.retryDelay, e.g. "37s"), else base*2**attempt."""
    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        details = details.get("error", {}).get("details", [])
    for item in details if isinstance(details, list) else []:
        if isinstance(item, dict) and str(item.get("@type", "")).endswith("RetryInfo"):
            m = re.fullmatch(r"\s*([\d.]+)s\s*", str(item.get("retryDelay", "")))
            if m:
                return float(m.group(1))
    return float(min(base * 2**attempt, max_backoff))


def _classify_transport(exc: BaseException) -> str | None:
    """httpx/httpcore connect errors -> "connection"; timeouts -> "timeout"; else None."""
    if type(exc).__module__.split(".")[0] not in ("httpx", "httpx2", "httpcore"):
        return None
    names = {c.__name__ for c in type(exc).__mro__}
    if names & {"ConnectError", "ConnectTimeout"}:
        return "connection"
    if names & {"TimeoutException", "ReadTimeout", "WriteTimeout", "PoolTimeout"}:
        return "timeout"
    return None


class _Retries:
    """Bookkeeping for one call's retry loop."""

    def __init__(self, provider: str, model: str, max_retries: int, sleep):
        self.provider, self.model = provider, model
        self.max_retries = max_retries
        self._sleep = sleep
        self.reasons: list[str] = []
        self.wait_ms = 0.0

    @property
    def count(self) -> int:
        return len(self.reasons)

    @property
    def backoffs(self) -> int:
        """Retries that waited; fallback switches and backup requests do not count."""
        return sum(1 for r in self.reasons if not r.startswith(("fallback", "hedge")))

    def can_retry(self, delay: float, max_backoff: float) -> bool:
        return self.backoffs < self.max_retries and delay <= max_backoff

    def note(self, reason: str, detail: str) -> None:
        """Record an extra request that needed no wait (a fallback switch or a backup request)."""
        self.reasons.append(reason)
        logger.info(
            "LLM %s provider=%s model=%s %s", reason, self.provider, self.model, detail
        )

    def wait(self, reason: str, delay: float) -> None:
        self.reasons.append(reason)
        self.wait_ms += delay * 1000
        logger.info(
            "LLM retry %d/%d provider=%s model=%s reason=%s wait=%.2fs",
            self.count, self.max_retries, self.provider, self.model, reason, delay,
        )  # fmt: skip
        self._sleep(delay)

    def error(self, kind, message: str) -> LLMError:
        return LLMError(
            kind, message, retries=self.count, retry_reasons=self.reasons, retry_wait_ms=self.wait_ms
        )


class GeminiLLM:
    def __init__(
        self,
        api_key: str | None,
        model: str,
        *,
        thinking_level: str | None = "low",
        max_output_tokens: int = 4096,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        max_backoff_seconds: float = 60.0,
        retry_429_base_seconds: float = 2.0,
        retry_5xx_base_seconds: float = 0.5,
        retry_timeouts: bool = False,
        compat: bool = False,
        fallback_models: Sequence[str] = (),
        hedge_after_seconds: float = 0.0,
        hedge_same_model: bool = False,
        client=None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.api_key = api_key
        self.model = model
        self.name = f"gemini:{model}"
        # On 429/5xx, switch at once to the next model (separate free-tier quota), no wait.
        self.fallback_models = tuple(m for m in fallback_models if m and m != model)
        # If a request is still running after this many seconds, send a backup request (to the
        # first fallback model, else the same model) and use whichever answers first. 0 = off.
        self.hedge_after_seconds = hedge_after_seconds
        # Send the backup request to the same model instead of the first fallback.
        self.hedge_same_model = hedge_same_model
        self._pool: ThreadPoolExecutor | None = None
        self.thinking_level = thinking_level
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.max_backoff_seconds = max_backoff_seconds
        self.retry_429_base_seconds = retry_429_base_seconds
        self.retry_5xx_base_seconds = retry_5xx_base_seconds
        self.retry_timeouts = retry_timeouts
        # compat: for models (Gemma) that reject system_instruction, JSON mode and thinking.
        self.compat = compat
        self._injected_client = client
        self._sleep = sleep

    @cached_property
    def client(self):
        if self._injected_client is not None:
            return self._injected_client
        if not self.api_key:
            raise LLMError("config", "GEMINI_API_KEY not set")
        from google import genai
        from google.genai import types

        # HttpOptions.timeout is in milliseconds. genai does not retry by default.
        return genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=int(self.timeout_seconds * 1000)),
        )

    def complete(
        self,
        system: str,
        prompt: str,
        *,
        schema: JSONSchema | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        from google.genai import errors, types

        client = self.client  # raises LLMError("config") before any call
        # No temperature: Google advises keeping the default for Gemini 3 models.
        contents = prompt
        if self.compat:
            contents = f"<instructions>\n{system}\n</instructions>\n\n{prompt}"
            if schema:
                contents += (
                    "\n\nReply with only a JSON object that matches this JSON schema: "
                    f"{json.dumps(schema)}"
                )
            config = types.GenerateContentConfig(
                max_output_tokens=max_tokens or self.max_output_tokens
            )
        else:
            config = types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=max_tokens or self.max_output_tokens,
                thinking_config=(
                    types.ThinkingConfig(thinking_level=self.thinking_level)
                    if self.thinking_level
                    else None
                ),
                response_mime_type="application/json" if schema else None,
                response_json_schema=schema,
            )
        rt = _Retries("gemini", self.model, self.max_retries, self._sleep)
        models = [self.model, *self.fallback_models]
        current = 0
        while True:
            try:
                resp, used = self._send(client, models, current, contents, config, rt)
                break
            except errors.APIError as e:
                code = e.code
                msg = str(e.message)
                if code in (401, 403) or (code == 400 and "API key" in msg):
                    raise LLMError("auth", f"{code} {msg}") from e
                if code in (429, 500, 503, 504) and current + 1 < len(models):
                    current += 1
                    rt.note(f"fallback_http_{code}", f"switching to {models[current]}")
                    continue
                if code in (429, 500, 503, 504):
                    kind = "rate_limit" if code == 429 else "api"
                    base = (
                        self.retry_429_base_seconds if code == 429 else self.retry_5xx_base_seconds
                    )
                    delay = _retry_delay(e, rt.backoffs, self.max_backoff_seconds, base)
                    # A long suggested wait usually means the daily quota is gone.
                    if not rt.can_retry(delay, self.max_backoff_seconds):
                        raise rt.error(kind, f"{code} {msg}") from e
                    rt.wait(f"http_{code}", delay)
                    continue
                raise rt.error("api", f"{code} {msg}") from e
            except LLMError:
                raise
            except Exception as e:  # httpx timeouts / connection errors
                reason = _classify_transport(e)
                if reason is None:
                    if type(e).__module__.split(".")[0] in ("httpx", "httpx2", "httpcore"):
                        raise rt.error("api", f"{type(e).__name__}: {e}") from e
                    raise
                if reason == "timeout" and not self.retry_timeouts:
                    raise rt.error("api", f"timeout: {type(e).__name__}: {e}") from e
                delay = _retry_delay(None, rt.backoffs, self.max_backoff_seconds, self.retry_5xx_base_seconds)
                if not rt.can_retry(delay, self.max_backoff_seconds):
                    prefix = "timeout: " if reason == "timeout" else ""
                    raise rt.error("api", f"{prefix}{type(e).__name__}: {e}") from e
                rt.wait(reason, delay)

        text = resp.text or ""
        if not text:
            for cand in resp.candidates or []:
                reason = str(getattr(cand, "finish_reason", ""))
                if "SAFETY" in reason or "PROHIBITED_CONTENT" in reason:
                    raise LLMError("refusal", f"finish_reason {reason}")
        usage = resp.usage_metadata
        in_tok = out_tok = None
        if usage is not None:
            in_tok = usage.prompt_token_count
            out_tok = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
        return LLMResponse(
            text=text,
            data=_parse_json(text, tolerant=self.compat) if schema else None,
            model=used,
            input_tokens=in_tok,
            output_tokens=out_tok,
            retries=rt.count,
            retry_reasons=tuple(rt.reasons),
            retry_wait_ms=rt.wait_ms,
        )

    def _send(self, client, models: list[str], current: int, contents, config, rt: _Retries):
        """One request to models[current], plus a backup request if it is slow.

        Returns (response, model that answered). If both requests fail, the last error is
        raised, so the caller's retry and fallback rules apply to it.
        """
        model = models[current]

        def call(name: str):
            return client.models.generate_content(model=name, contents=contents, config=config)

        if self.hedge_after_seconds <= 0:
            return call(model), model
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="llm-hedge")
        first = self._pool.submit(call, model)
        done, _ = wait([first], timeout=self.hedge_after_seconds)
        if done:
            return first.result(), model
        backup = model
        if not self.hedge_same_model and current + 1 < len(models):
            backup = models[current + 1]
        rt.note("hedge", f"no answer after {self.hedge_after_seconds:.1f}s; backup to {backup}")
        second = self._pool.submit(call, backup)
        names = {first: model, second: backup}
        pending = set(names)
        error: BaseException | None = None
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    return future.result(), names[future]
                except BaseException as e:  # keep waiting for the other request
                    error = e
        assert error is not None
        raise error


def _anthropic_delay(exc: Any, attempt: int, max_backoff: float, base: float) -> float:
    """`retry-after` header (seconds) if present, else base*2**attempt."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    try:
        value = headers.get("retry-after") if headers is not None else None
        if value is not None:
            return max(0.0, float(value))
    except (TypeError, ValueError):
        pass
    return float(min(base * 2**attempt, max_backoff))


class AnthropicLLM:
    def __init__(
        self,
        model: str,
        *,
        effort: str = "low",
        fallbacks: bool = True,
        max_output_tokens: int = 4096,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        max_backoff_seconds: float = 60.0,
        retry_429_base_seconds: float = 2.0,
        retry_5xx_base_seconds: float = 0.5,
        retry_timeouts: bool = False,
        client=None,
        settings: Settings | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.model = model
        self.name = f"anthropic:{model}"
        self.effort = effort
        self.fallbacks = fallbacks
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.max_backoff_seconds = max_backoff_seconds
        self.retry_429_base_seconds = retry_429_base_seconds
        self.retry_5xx_base_seconds = retry_5xx_base_seconds
        self.retry_timeouts = retry_timeouts
        self._injected_client = client
        self._settings = settings
        self._sleep = sleep

    @cached_property
    def client(self):
        if self._injected_client is not None:
            return self._injected_client
        import anthropic

        # The SDK reads credentials (WIF or API key) from the process environment.
        (self._settings or get_settings()).export_anthropic_env()
        # max_retries=0: our own loop retries, so the reasons are visible.
        return anthropic.Anthropic(max_retries=0, timeout=self.timeout_seconds)

    def complete(
        self,
        system: str,
        prompt: str,
        *,
        schema: JSONSchema | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        import anthropic

        client = self.client
        output_config: dict[str, Any] = {"effort": self.effort}
        if schema:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        # Opus 5.5 always thinks and rejects temperature: send neither.
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens or self.max_output_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config=output_config,
        )
        rt = _Retries("anthropic", self.model, self.max_retries, self._sleep)
        while True:
            try:
                if self.fallbacks:
                    resp = client.beta.messages.create(
                        **kwargs, betas=[_ANTHROPIC_FALLBACK_BETA], fallbacks="default"
                    )
                else:
                    resp = client.messages.create(**kwargs)
                break
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
                raise LLMError("auth", str(e)) from e
            except anthropic.APIStatusError as e:
                code = e.status_code
                kind = "rate_limit" if code == 429 else "api"
                if code not in (429, 500, 503, 504, 529):
                    raise rt.error(kind, str(e)) from e
                base = self.retry_429_base_seconds if code == 429 else self.retry_5xx_base_seconds
                delay = _anthropic_delay(e, rt.count, self.max_backoff_seconds, base)
                if not rt.can_retry(delay, self.max_backoff_seconds):
                    raise rt.error(kind, str(e)) from e
                rt.wait(f"http_{code}", delay)
            except anthropic.APIConnectionError as e:  # APITimeoutError is a subclass
                reason = "timeout" if isinstance(e, anthropic.APITimeoutError) else "connection"
                delay = _retry_delay(None, rt.count, self.max_backoff_seconds, self.retry_5xx_base_seconds)
                if (reason == "timeout" and not self.retry_timeouts) or not rt.can_retry(
                    delay, self.max_backoff_seconds
                ):
                    prefix = "timeout: " if reason == "timeout" else ""
                    raise rt.error("api", f"{prefix}{e}") from e
                rt.wait(reason, delay)

        if resp.stop_reason == "refusal":
            raise rt.error("refusal", "the model refused the request")
        text = "".join(b.text for b in resp.content if b.type == "text")
        return LLMResponse(
            text=text,
            data=_parse_json(text) if schema else None,
            model=getattr(resp, "model", None) or self.model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            retries=rt.count,
            retry_reasons=tuple(rt.reasons),
            retry_wait_ms=rt.wait_ms,
        )


class FakeLLM:
    """Canned responses for tests: dict -> JSON, str -> raw text, Exception -> raised."""

    name = "fake"

    def __init__(self, responses: Sequence[dict | str | Exception]):
        self._responses = list(responses)
        self.calls: list[dict] = []

    def complete(
        self,
        system: str,
        prompt: str,
        *,
        schema: JSONSchema | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {"system": system, "prompt": prompt, "schema": schema, "max_tokens": max_tokens}
        )
        if not self._responses:
            raise AssertionError("FakeLLM exhausted")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, dict):
            return LLMResponse(text=json.dumps(item), data=item, model="fake")
        return LLMResponse(text=item, data=_parse_json(item), model="fake")


def get_llm(settings: Settings | None = None) -> LLM:
    """Build the provider chosen by LLM_PROVIDER. No network at construction."""
    s = settings or get_settings()
    if s.llm_provider == "anthropic":
        return AnthropicLLM(
            s.anthropic_model,
            effort=s.anthropic_effort,
            fallbacks=s.anthropic_fallbacks,
            max_output_tokens=s.llm_max_output_tokens,
            timeout_seconds=s.llm_timeout_seconds,
            max_retries=s.llm_max_retries,
            max_backoff_seconds=s.llm_max_backoff_seconds,
            retry_429_base_seconds=s.llm_retry_429_base_seconds,
            retry_5xx_base_seconds=s.llm_retry_5xx_base_seconds,
            retry_timeouts=s.llm_retry_timeouts,
            settings=s,
        )
    key = s.gemini_api_key.get_secret_value() if s.gemini_api_key else None
    return GeminiLLM(
        key,
        s.gemini_model,
        thinking_level=s.gemini_thinking_level,
        max_output_tokens=s.llm_max_output_tokens,
        timeout_seconds=s.llm_timeout_seconds,
        max_retries=s.llm_max_retries,
        max_backoff_seconds=s.llm_max_backoff_seconds,
        retry_429_base_seconds=s.llm_retry_429_base_seconds,
        retry_5xx_base_seconds=s.llm_retry_5xx_base_seconds,
        retry_timeouts=s.llm_retry_timeouts,
        fallback_models=[m.strip() for m in s.gemini_fallback_models.split(",") if m.strip()],
        hedge_after_seconds=s.llm_hedge_after_seconds,
        hedge_same_model=s.llm_hedge_same_model,
    )
