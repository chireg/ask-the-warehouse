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
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Literal, Protocol

from warehouse_agent.config import Settings, get_settings

JSONSchema = dict[str, Any]

_ANTHROPIC_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    """A failed LLM call. `kind` says why, so callers can decide whether to retry."""

    def __init__(
        self,
        kind: Literal["rate_limit", "auth", "refusal", "bad_output", "api", "config", "budget"],
        message: str,
    ):
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.message = message


@dataclass(frozen=True)
class LLMResponse:
    text: str  # raw text (a JSON string when a schema was given)
    data: dict | None  # parsed JSON object when a schema was given and it parsed, else None
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None  # includes thinking tokens where reported
    # Retries done by our loop (429/5xx). Anthropic SDK-internal retries are not visible.
    retries: int = 0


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


def _parse_json(text: str) -> dict | None:
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _retry_delay(exc: Any, attempt: int, max_backoff: float) -> float:
    """Server-suggested wait (RetryInfo.retryDelay, e.g. "37s"), else exponential backoff."""
    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        details = details.get("error", {}).get("details", [])
    for item in details if isinstance(details, list) else []:
        if isinstance(item, dict) and str(item.get("@type", "")).endswith("RetryInfo"):
            m = re.fullmatch(r"\s*([\d.]+)s\s*", str(item.get("retryDelay", "")))
            if m:
                return float(m.group(1))
    return float(min(2**attempt, max_backoff))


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
        client=None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.api_key = api_key
        self.model = model
        self.name = f"gemini:{model}"
        self.thinking_level = thinking_level
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.max_backoff_seconds = max_backoff_seconds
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
        retries = 0
        while True:
            try:
                resp = client.models.generate_content(
                    model=self.model, contents=prompt, config=config
                )
                break
            except errors.APIError as e:
                code = e.code
                msg = str(e.message)
                if code in (401, 403) or (code == 400 and "API key" in msg):
                    raise LLMError("auth", f"{code} {msg}") from e
                if code in (429, 500, 503, 504):
                    kind = "rate_limit" if code == 429 else "api"
                    delay = _retry_delay(e, retries, self.max_backoff_seconds)
                    # A long suggested wait usually means the daily quota is gone.
                    if delay > self.max_backoff_seconds or retries >= self.max_retries:
                        raise LLMError(kind, f"{code} {msg}") from e
                    self._sleep(delay)
                    retries += 1
                    continue
                raise LLMError("api", f"{code} {msg}") from e
            except LLMError:
                raise
            except Exception as e:  # httpx timeouts / connection errors
                if type(e).__module__.split(".")[0] in ("httpx", "httpx2", "httpcore"):
                    raise LLMError("api", f"{type(e).__name__}: {e}") from e
                raise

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
            data=_parse_json(text) if schema else None,
            model=self.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            retries=retries,
        )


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
        client=None,
        settings: Settings | None = None,
    ):
        self.model = model
        self.name = f"anthropic:{model}"
        self.effort = effort
        self.fallbacks = fallbacks
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._injected_client = client
        self._settings = settings

    @cached_property
    def client(self):
        if self._injected_client is not None:
            return self._injected_client
        import anthropic

        # The SDK reads credentials (WIF or API key) from the process environment.
        (self._settings or get_settings()).export_anthropic_env()
        # The SDK retries 429 and 5xx itself, honouring retry-after.
        return anthropic.Anthropic(max_retries=self.max_retries, timeout=self.timeout_seconds)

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
        try:
            if self.fallbacks:
                resp = client.beta.messages.create(
                    **kwargs, betas=[_ANTHROPIC_FALLBACK_BETA], fallbacks="default"
                )
            else:
                resp = client.messages.create(**kwargs)
        except anthropic.RateLimitError as e:
            raise LLMError("rate_limit", str(e)) from e
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise LLMError("auth", str(e)) from e
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            raise LLMError("api", str(e)) from e

        if resp.stop_reason == "refusal":
            raise LLMError("refusal", "the model refused the request")
        text = "".join(b.text for b in resp.content if b.type == "text")
        return LLMResponse(
            text=text,
            data=_parse_json(text) if schema else None,
            model=getattr(resp, "model", None) or self.model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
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
    )
