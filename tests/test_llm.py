"""LLM layer tests: fake clients only, no network."""

from types import SimpleNamespace

import logging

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
        self.resp = list(resp) if isinstance(resp, list) else resp
        self.calls = []
        create = lambda **kw: self._create("beta", kw)  # noqa: E731
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))
        self.messages = SimpleNamespace(create=lambda **kw: self._create("plain", kw))

    def _create(self, which, kw):
        self.calls.append((which, kw))
        o = self.resp.pop(0) if isinstance(self.resp, list) else self.resp
        if isinstance(o, Exception):
            raise o
        return o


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
    llm = AnthropicLLM(
        "m", client=FakeAnthropic(exc_cls("boom", response=resp, body=None)), sleep=lambda s: None
    )
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "p")
    assert ei.value.kind == kind


def test_anthropic_connection_error():
    exc = anthropic.APIConnectionError(request=httpx.Request("POST", "http://x"))
    with pytest.raises(LLMError) as ei:
        AnthropicLLM("m", client=FakeAnthropic(exc), sleep=lambda s: None).complete("s", "p")
    assert ei.value.kind == "api"
    assert ei.value.retries == 3 and ei.value.retry_reasons == ("connection",) * 3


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


# ---- retry reasons ----


def test_gemini_retry_503_short_backoff():
    llm, sleeps = gemini(FakeGenai([err(503), err(503), gemini_resp()]))
    r = llm.complete("s", "p", schema=SCHEMA)
    assert sleeps == [0.5, 1.0]
    assert r.retry_reasons == ("http_503", "http_503")
    assert r.retry_wait_ms == 1500 and r.retries == 2


def test_gemini_retry_429_uses_retry_delay():
    llm, sleeps = gemini(FakeGenai([err(429, "7s"), gemini_resp()]))
    r = llm.complete("s", "p")
    assert sleeps == [7.0] and r.retry_reasons == ("http_429",)


def test_gemini_retry_429_without_hint_uses_429_base():
    llm, sleeps = gemini(FakeGenai([err(429), gemini_resp()]))
    r = llm.complete("s", "p")
    assert sleeps == [2.0] and r.retry_reasons == ("http_429",) and r.retry_wait_ms == 2000


def test_gemini_retry_500_and_504():
    llm, sleeps = gemini(FakeGenai([err(500), err(504), gemini_resp()]))
    r = llm.complete("s", "p")
    assert r.retry_reasons == ("http_500", "http_504") and sleeps == [0.5, 1.0]


def test_gemini_connection_error_retried():
    llm, sleeps = gemini(FakeGenai([httpx.ConnectError("x"), gemini_resp()]))
    r = llm.complete("s", "p")
    assert r.retry_reasons == ("connection",) and sleeps == [0.5]


def test_gemini_read_timeout_not_retried_by_default():
    client = FakeGenai([httpx.ReadTimeout("slow")])
    llm, sleeps = gemini(client)
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "p")
    assert ei.value.kind == "api" and "timeout" in ei.value.message
    assert ei.value.retries == 0 and sleeps == [] and len(client.calls) == 1


def test_gemini_read_timeout_retried_when_enabled():
    llm, sleeps = gemini(FakeGenai([httpx.ReadTimeout("slow"), gemini_resp()]), retry_timeouts=True)
    r = llm.complete("s", "p")
    assert r.retry_reasons == ("timeout",) and sleeps == [0.5]


def test_gemini_exhausted_retries_carry_reasons():
    llm, sleeps = gemini(FakeGenai([err(503)] * 4), max_retries=3)
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "p")
    e = ei.value
    assert e.kind == "api" and e.retries == 3
    assert e.retry_reasons == ("http_503",) * 3 and e.retry_wait_ms == 3500


def test_gemini_quota_fast_fail_keeps_reason():
    llm, sleeps = gemini(FakeGenai([err(429, "3600s")]))
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "p")
    assert ei.value.kind == "rate_limit" and sleeps == []
    assert ei.value.retry_reasons == ()  # no retry happened


def test_retry_logged_at_info(caplog):
    llm, _ = gemini(FakeGenai([err(503), gemini_resp()]))
    with caplog.at_level(logging.INFO, logger="warehouse_agent.llm"):
        llm.complete("s", "p")
    assert any("reason=http_503 wait=0.50s" in m for m in caplog.messages)
    assert any("LLM retry 1/3 provider=gemini" in m for m in caplog.messages)


def _status_exc(cls, status, headers=None):
    resp = httpx.Response(status, headers=headers, request=httpx.Request("POST", "https://x"))
    return cls("boom", response=resp, body=None)


def test_anthropic_retries_rate_limit_with_retry_after():
    exc = _status_exc(anthropic.RateLimitError, 429, {"retry-after": "3"})
    sleeps = []
    llm = AnthropicLLM("m", client=FakeAnthropic([exc, a_resp()]), sleep=sleeps.append)
    r = llm.complete("s", "p")
    assert sleeps == [3.0] and r.retry_reasons == ("http_429",)
    assert r.retries == 1 and r.retry_wait_ms == 3000


def test_anthropic_overloaded_529_and_connection():
    exc529 = _status_exc(anthropic.APIStatusError, 529)
    conn = anthropic.APIConnectionError(request=httpx.Request("POST", "https://x"))
    sleeps = []
    llm = AnthropicLLM("m", client=FakeAnthropic([exc529, conn, a_resp()]), sleep=sleeps.append)
    r = llm.complete("s", "p")
    assert r.retry_reasons == ("http_529", "connection") and sleeps == [0.5, 1.0]


def test_anthropic_auth_not_retried():
    exc = _status_exc(anthropic.AuthenticationError, 401)
    client = FakeAnthropic([exc])
    sleeps = []
    with pytest.raises(LLMError) as ei:
        AnthropicLLM("m", client=client, sleep=sleeps.append).complete("s", "p")
    assert ei.value.kind == "auth" and sleeps == [] and len(client.calls) == 1


def test_anthropic_timeout_not_retried_by_default():
    exc = anthropic.APITimeoutError(request=httpx.Request("POST", "https://x"))
    sleeps = []
    with pytest.raises(LLMError) as ei:
        AnthropicLLM("m", client=FakeAnthropic([exc]), sleep=sleeps.append).complete("s", "p")
    assert "timeout" in ei.value.message and sleeps == []


def test_get_llm_passes_retry_settings():
    s = make(
        LLM_PROVIDER="gemini", gemini_api_key="k", llm_retry_429_base_seconds=3.0,
        llm_retry_5xx_base_seconds=0.25, llm_retry_timeouts=True,
    )
    g = get_llm(s)
    assert (g.retry_429_base_seconds, g.retry_5xx_base_seconds, g.retry_timeouts) == (3.0, 0.25, True)
    a = get_llm(make(LLM_PROVIDER="anthropic", llm_retry_5xx_base_seconds=0.25))
    assert a.retry_5xx_base_seconds == 0.25


def test_anthropic_sdk_client_has_no_internal_retries(monkeypatch):
    seen = {}
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: seen.update(kw) or object())
    llm = AnthropicLLM("m", settings=make(LLM_PROVIDER="anthropic"))
    llm.client
    assert seen["max_retries"] == 0


# ---- compat mode (Gemma judge) ----


def test_compat_inlines_system_and_omits_schema():
    client = FakeGenai([gemini_resp()])
    llm, _ = gemini(client, compat=True, thinking_level="low")
    r = llm.complete("SYS", "hi", schema=SCHEMA)
    kw = client.calls[0]
    cfg = kw["config"]
    assert kw["contents"].startswith("<instructions>\nSYS\n</instructions>\n\nhi")
    assert "Reply with only a JSON object that matches this JSON schema:" in kw["contents"]
    assert '"sql"' in kw["contents"]
    assert cfg.system_instruction is None and cfg.thinking_config is None
    assert cfg.response_mime_type is None and cfg.response_json_schema is None
    assert r.data == {"sql": "SELECT 1", "notes": "n"}


def test_compat_parses_fenced_json():
    llm, _ = gemini(FakeGenai([gemini_resp('```json\n{"a": 1}\n```')]), compat=True)
    assert llm.complete("s", "p", schema=SCHEMA).data == {"a": 1}


def test_compat_parses_json_with_prose_around_it():
    text = 'Sure! Here you go: {"a": {"b": "x}y"}, "c": 2} Hope that helps.'
    llm, _ = gemini(FakeGenai([gemini_resp(text)]), compat=True)
    assert llm.complete("s", "p", schema=SCHEMA).data == {"a": {"b": "x}y"}, "c": 2}
    llm2, _ = gemini(FakeGenai([gemini_resp("no json here")]), compat=True)
    assert llm2.complete("s", "p", schema=SCHEMA).data is None


def test_non_compat_unchanged():
    client = FakeGenai([gemini_resp('```json\n{"a": 1}\n```')])
    llm, _ = gemini(client)
    r = llm.complete("sys", "hi", schema=SCHEMA)
    kw = client.calls[0]
    assert kw["contents"] == "hi" and kw["config"].system_instruction == "sys"
    assert kw["config"].response_mime_type == "application/json"
    assert r.data is None  # strict parse only


def test_gemini_switches_to_fallback_model_without_waiting():
    client = FakeGenai([err(503), gemini_resp()])
    llm, sleeps = gemini(client, fallback_models=["fb", "m"])
    r = llm.complete("sys", "hi", schema=SCHEMA)
    assert [c["model"] for c in client.calls] == ["m", "fb"]
    assert sleeps == []
    assert (r.model, r.retry_reasons) == ("fb", ("fallback_http_503",))


def test_gemini_backs_off_on_the_last_model_after_fallbacks_are_used():
    client = FakeGenai([err(429), err(503), gemini_resp()])
    llm, sleeps = gemini(client, fallback_models=["fb"])
    r = llm.complete("sys", "hi", schema=SCHEMA)
    assert [c["model"] for c in client.calls] == ["m", "fb", "fb"]
    assert sleeps == [0.5]
    assert r.retry_reasons == ("fallback_http_429", "http_503")


class ByModel:
    """Fake client whose answer depends on the model; `slow` models block until released."""

    def __init__(self, outcomes, slow=()):
        import threading

        self.outcomes = outcomes
        self.slow = set(slow)
        self.release = threading.Event()
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._gen)

    def _gen(self, *, model, contents, config):
        self.calls.append(model)
        if model in self.slow:
            assert self.release.wait(5)
        o = self.outcomes[model]
        if isinstance(o, Exception):
            raise o
        return o


def test_gemini_backup_request_wins_when_the_first_is_slow():
    client = ByModel({"m": gemini_resp('{"sql":"slow"}'), "fb": gemini_resp()}, slow={"m"})
    llm, _ = gemini(client, fallback_models=["fb"], hedge_after_seconds=0.05)
    r = llm.complete("sys", "hi", schema=SCHEMA)
    client.release.set()
    assert (r.model, r.data["sql"], r.retry_reasons) == ("fb", "SELECT 1", ("hedge",))
    assert client.calls == ["m", "fb"]


def test_gemini_no_backup_request_when_the_answer_is_fast():
    client = ByModel({"m": gemini_resp(), "fb": gemini_resp()})
    llm, _ = gemini(client, fallback_models=["fb"], hedge_after_seconds=1.0)
    r = llm.complete("sys", "hi", schema=SCHEMA)
    assert (r.model, r.retries, client.calls) == ("m", 0, ["m"])


def test_gemini_backup_request_failure_waits_for_the_first():
    client = ByModel({"m": gemini_resp(), "fb": err(503)}, slow={"m"})
    llm, _ = gemini(client, fallback_models=["fb"], hedge_after_seconds=0.05)
    import threading

    timer = threading.Timer(0.2, client.release.set)
    timer.start()
    r = llm.complete("sys", "hi", schema=SCHEMA)
    assert r.model == "m"


def test_get_llm_passes_fallback_and_backup_settings():
    s = Settings(_env_file=None, gemini_api_key="k", gemini_fallback_models=" a , b ,",
                 llm_hedge_after_seconds=2.5)
    llm = get_llm(s)
    assert (llm.fallback_models, llm.hedge_after_seconds) == (("a", "b"), 2.5)


def test_gemini_backup_request_can_use_the_same_model():
    class Counting(ByModel):
        def _gen(self, *, model, contents, config):
            self.calls.append(model)
            if len(self.calls) == 1:
                assert self.release.wait(5)
            return self.outcomes[model]

    client = Counting({"m": gemini_resp(), "fb": gemini_resp()})
    llm, _ = gemini(client, fallback_models=["fb"], hedge_after_seconds=0.05,
                    hedge_same_model=True)
    r = llm.complete("sys", "hi", schema=SCHEMA)
    client.release.set()
    assert (r.model, client.calls, r.retry_reasons) == ("m", ["m", "m"], ("hedge",))
