"""LLM layer tests: fake clients only, no network."""

from types import SimpleNamespace

import anthropic
import httpx
import pytest
from google.genai import errors, types

from warehouse_agent.config import Settings
from warehouse_agent.llm import AnthropicLLM, FakeLLM, GeminiLLM, LLMError, get_llm

SCHEMA = {"type": "object", "properties": {"sql": {"type": "string"}}}


def gemini_resp(text='{"sql":"SELECT 1","notes":"n"}', candidates=()):
    return SimpleNamespace(
        text=text,
        candidates=list(candidates),
        usage_metadata=SimpleNamespace(
            prompt_token_count=10, candidates_token_count=5, thoughts_token_count=3
        ),
    )


def err(code, delay=None):
    details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}] if delay else []
    return errors.ClientError(
        code, {"error": {"code": code, "message": "q", "status": "X", "details": details}}
    )


class FakeGenai:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._gen)

    def _gen(self, **kw):
        self.calls.append(kw)
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o


def gemini(client, **kw):
    sleeps = []
    llm = GeminiLLM("k", "m", client=client, sleep=sleeps.append, **kw)
    return llm, sleeps


def test_gemini_happy_path():
    client = FakeGenai([gemini_resp()])
    llm, _ = gemini(client)
    r = llm.complete("sys", "hi", schema=SCHEMA)
    assert r.data == {"sql": "SELECT 1", "notes": "n"}
    assert (r.input_tokens, r.output_tokens, r.retries) == (10, 8, 0)
    kw = client.calls[0]
    assert kw["model"] == "m" and kw["contents"] == "hi"
    cfg = kw["config"]
    assert cfg.system_instruction == "sys"
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_json_schema == SCHEMA
    assert cfg.max_output_tokens == 4096
    assert cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert cfg.temperature is None


def test_gemini_no_schema():
    client = FakeGenai([gemini_resp("hello")])
    llm, _ = gemini(client)
    r = llm.complete("s", "p")
    assert r.data is None and r.text == "hello"
    assert client.calls[0]["config"].response_mime_type is None


def test_gemini_invalid_json():
    llm, _ = gemini(FakeGenai([gemini_resp("not json")]))
    r = llm.complete("s", "p", schema=SCHEMA)
    assert r.data is None and r.text == "not json"


def test_gemini_429_then_success():
    llm, sleeps = gemini(FakeGenai([err(429, "2s"), gemini_resp()]))
    r = llm.complete("s", "p", schema=SCHEMA)
    assert sleeps == [2.0] and r.retries == 1


def test_gemini_429_long_delay_fails_at_once():
    llm, sleeps = gemini(FakeGenai([err(429, "3600s")]))
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "p")
    assert ei.value.kind == "rate_limit" and sleeps == []


def test_gemini_429_always_exhausts_retries():
    llm, sleeps = gemini(FakeGenai([err(429), err(429), err(429)]), max_retries=2)
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "p")
    assert ei.value.kind == "rate_limit" and len(sleeps) == 2


def test_gemini_auth_no_retry():
    client = FakeGenai([err(403)])
    llm, sleeps = gemini(client)
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "p")
    assert ei.value.kind == "auth" and sleeps == [] and len(client.calls) == 1


def test_gemini_safety_refusal():
    cand = SimpleNamespace(finish_reason="SAFETY")
    llm, _ = gemini(FakeGenai([gemini_resp("", [cand])]))
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "p")
    assert ei.value.kind == "refusal"


def test_gemini_without_key_fails_on_use():
    llm = GeminiLLM(None, "m")
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "p")
    assert ei.value.kind == "config"


class FakeAnthropic:
    def __init__(self, resp):
        self.resp = resp
        self.calls = []
        create = lambda **kw: self._create("beta", kw)  # noqa: E731
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))
        self.messages = SimpleNamespace(create=lambda **kw: self._create("plain", kw))

    def _create(self, which, kw):
        self.calls.append((which, kw))
        if isinstance(self.resp, Exception):
            raise self.resp
        return self.resp


def a_resp(stop="end_turn"):
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text='{"sql":"SELECT 1","notes":""}'),
        ],
        stop_reason=stop,
        usage=SimpleNamespace(input_tokens=7, output_tokens=4),
        model="claude-opus-5-5",
    )


def test_anthropic_happy_path():
    client = FakeAnthropic(a_resp())
    r = AnthropicLLM("claude-opus-5-5", client=client).complete("sys", "hi", schema=SCHEMA)
    assert r.data == {"sql": "SELECT 1", "notes": ""}
    assert (r.input_tokens, r.output_tokens) == (7, 4)
    which, kw = client.calls[0]
    assert which == "beta"
    assert kw["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": SCHEMA},
    }
    assert kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["fallbacks"] == "default"
    assert "temperature" not in kw and "thinking" not in kw
    assert kw["system"] == "sys"


def test_anthropic_without_fallbacks():
    client = FakeAnthropic(a_resp())
    AnthropicLLM("m", fallbacks=False, client=client).complete("s", "p")
    which, kw = client.calls[0]
    assert which == "plain" and "betas" not in kw and "fallbacks" not in kw
    assert kw["output_config"] == {"effort": "low"}


def test_anthropic_refusal():
    llm = AnthropicLLM("m", client=FakeAnthropic(a_resp("refusal")))
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "p")
    assert ei.value.kind == "refusal"


@pytest.mark.parametrize(
    "exc_cls,status,kind",
    [
        (anthropic.RateLimitError, 429, "rate_limit"),
        (anthropic.AuthenticationError, 401, "auth"),
        (anthropic.PermissionDeniedError, 403, "auth"),
        (anthropic.InternalServerError, 500, "api"),
    ],
)
def test_anthropic_error_mapping(exc_cls, status, kind):
    resp = httpx.Response(status, request=httpx.Request("POST", "http://x"))
    llm = AnthropicLLM("m", client=FakeAnthropic(exc_cls("boom", response=resp, body=None)))
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "p")
    assert ei.value.kind == kind


def test_anthropic_connection_error():
    exc = anthropic.APIConnectionError(request=httpx.Request("POST", "http://x"))
    with pytest.raises(LLMError) as ei:
        AnthropicLLM("m", client=FakeAnthropic(exc)).complete("s", "p")
    assert ei.value.kind == "api"


def make(**env):
    return Settings(_env_file=None, **{k.lower(): v for k, v in env.items()})


def test_get_llm_gemini_is_lazy():
    llm = get_llm(make(LLM_PROVIDER="gemini", gemini_api_key="k"))
    assert isinstance(llm, GeminiLLM)
    assert llm.name == f"gemini:{llm.model}"
    assert "client" not in llm.__dict__


def test_get_llm_anthropic_is_lazy():
    llm = get_llm(make(LLM_PROVIDER="anthropic"))
    assert isinstance(llm, AnthropicLLM)
    assert llm.name == "anthropic:claude-opus-5-5"
    assert "client" not in llm.__dict__


def test_fake_llm():
    boom = RuntimeError("x")
    fake = FakeLLM([{"a": 1}, "not json", '{"b": 2}', boom])
    assert fake.complete("s", "p", schema=SCHEMA, max_tokens=5).data == {"a": 1}
    r = fake.complete("s2", "p2")
    assert r.text == "not json" and r.data is None
    assert fake.complete("s", "p").data == {"b": 2}
    with pytest.raises(RuntimeError):
        fake.complete("s", "p")
    with pytest.raises(AssertionError, match="FakeLLM exhausted"):
        fake.complete("s", "p")
    assert fake.calls[0] == {"system": "s", "prompt": "p", "schema": SCHEMA, "max_tokens": 5}
    assert len(fake.calls) == 5


def test_budget_error_kind():
    e = LLMError("budget", "x")
    assert e.kind == "budget"
    assert str(e).startswith("budget:")
