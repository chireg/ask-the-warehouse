"""Offline contract and lifecycle checks for the FastAPI app."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi.testclient import TestClient

from warehouse_agent.agent.types import AgentResult, Evidence, Turn
from warehouse_agent.api import create_app
from warehouse_agent.config import Settings


class FakeAgent:
    def __init__(self, status="answered"):
        self.status = status
        self.calls = []
        self.result = None
        self.closed = 0

    def ask(self, question, history):
        self.calls.append((question, history))
        self.result = AgentResult(
            run_id="test",
            question=question,
            answer="One order [S1].",
            status=self.status,
            citations=[{"ref": "S1", "kind": "sql", "citation": "sql:test"}],
            evidence=[Evidence("S1", "sql", "sql:test", "orders: 1")],
            sql={"sql": "SELECT 1", "columns": ["orders"], "rows": [[1]]},
            warnings=["A warning"],
            error="A domain error" if self.status == "error" else None,
        )
        return self.result

    def close(self):
        self.closed += 1


@pytest.fixture
def settings():
    return Settings(_env_file=None, agent_max_question_chars=50, agent_warmup=False)


def test_health_does_not_initialize_agent(settings):
    def factory():
        pytest.fail("Health check or shutdown initialized the agent")

    with TestClient(create_app(settings=settings, agent_factory=factory)) as client:
        assert client.get("/health").json() == {"status": "ok", "warmup": "disabled", "warmup_ms": None}


@pytest.mark.parametrize("status", ["answered", "partial", "clarify", "error"])
def test_ask_preserves_full_result_and_converts_history(settings, status):
    fake = FakeAgent(status)
    with TestClient(create_app(settings=settings, agent_factory=lambda: fake)) as client:
        response = client.post(
            "/ask",
            json={
                "question": "How many?",
                "history": [
                    {"question": "How many orders?", "answer": "Two orders."},
                    {"question": "In September?", "answer": "One order."},
                ],
            },
        )

        assert response.status_code == 200
        assert response.json() == fake.result.to_dict()
        assert fake.calls == [
            ("How many?", [Turn("How many orders?", "Two orders."), Turn("In September?", "One order.")]),
        ]
        assert fake.closed == 0

    assert fake.closed == 1


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": 123},
        {"question": " \n\t"},
        {"question": "x" * 51},
        {"question": "Orders?", "history": {}},
        {"question": "Orders?", "history": [{"question": "Orders?"}]},
        {"question": "Orders?", "history": [{"question": "Orders?", "answer": " "}]},
    ],
)
def test_invalid_request_rejected_before_initialization(settings, body):
    def factory():
        pytest.fail("Invalid request initialized the agent")

    with TestClient(create_app(settings=settings, agent_factory=factory)) as client:
        assert client.post("/ask", json=body).status_code == 422
        assert client.post(
            "/ask", content="{", headers={"Content-Type": "application/json"}
        ).status_code == 422


def test_initialization_is_retried_after_failure(settings):
    fake = FakeAgent()
    attempts = 0

    def factory():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("internal connection string")
        return fake

    with TestClient(create_app(settings=settings, agent_factory=factory)) as client:
        first = client.post("/ask", json={"question": "x" * 50})
        assert first.status_code == 503
        assert first.json() == {"detail": "The warehouse agent is unavailable"}
        assert client.post("/ask", json={"question": "x" * 50}).status_code == 200
        assert fake.calls == [("x" * 50, [])]
    assert attempts == 2
    assert fake.closed == 1


def test_unexpected_ask_failure_returns_a_generic_error(settings):
    class FailingAgent(FakeAgent):
        def ask(self, question, history):
            raise RuntimeError("internal connection string")

    fake = FailingAgent()
    with TestClient(create_app(settings=settings, agent_factory=lambda: fake)) as client:
        response = client.post("/ask", json={"question": "Orders?"})
        assert response.status_code == 500
        assert response.json() == {"detail": "The warehouse agent could not complete the request"}
    assert fake.closed == 1


def test_concurrent_asks_share_one_agent_and_leave_health_responsive(settings):
    initializing = Event()
    release_factory = Event()
    asking = Event()
    release_ask = Event()
    second_ask = Event()
    builds = []

    class BlockingAgent(FakeAgent):
        def ask(self, question, history):
            if question == "First":
                asking.set()
                assert release_ask.wait(timeout=5)
            else:
                second_ask.set()
            return super().ask(question, history)

    fake = BlockingAgent()

    def factory():
        builds.append(fake)
        initializing.set()
        assert release_factory.wait(timeout=5)
        return fake

    with TestClient(create_app(settings=settings, agent_factory=factory)) as client:
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(client.post, "/ask", json={"question": "First"})
            try:
                assert initializing.wait(timeout=5)
                second = executor.submit(client.post, "/ask", json={"question": "Second"})
                assert client.get("/health").status_code == 200
                release_factory.set()
                assert asking.wait(timeout=5)
                assert not second_ask.wait(timeout=0.1)
            finally:
                release_factory.set()
                release_ask.set()
            assert first.result(timeout=5).status_code == 200
            assert second.result(timeout=5).status_code == 200

    assert builds == [fake]
    assert fake.calls == [("First", []), ("Second", [])]
    assert fake.closed == 1


class WarmAgent(FakeAgent):
    def __init__(self, gate=None, ok=True):
        super().__init__()
        self.gate, self.ok, self.warmups = gate, ok, 0

    def warmup(self):
        if self.gate:
            self.gate.wait(5)
        self.warmups += 1
        return {"ok": self.ok, "ms": 12.5, "error": None if self.ok else "boom", "llm_calls": 0}


def _wait_status(client, want):
    import time

    for _ in range(100):
        h = client.get("/health").json()
        if h["warmup"] == want:
            return h
        time.sleep(0.02)
    raise AssertionError(h)


def test_warmup_pending_then_done_and_ask_reuses_agent():
    gate, agents = Event(), []

    def factory():
        agents.append(WarmAgent(gate))
        return agents[0]

    cfg = Settings(_env_file=None, agent_warmup=True)
    with TestClient(create_app(settings=cfg, agent_factory=factory)) as client:
        assert client.get("/health").json()["warmup"] == "pending"
        gate.set()
        h = _wait_status(client, "done")
        assert h["warmup_ms"] == 12.5
        assert client.post("/ask", json={"question": "q"}).status_code == 200
    assert len(agents) == 1 and agents[0].warmups == 1


def test_ask_waits_for_warmup_lock():
    gate = Event()
    cfg = Settings(_env_file=None, agent_warmup=True)
    with TestClient(create_app(settings=cfg, agent_factory=lambda: WarmAgent(gate))) as client:
        with ThreadPoolExecutor(1) as pool:
            fut = pool.submit(client.post, "/ask", json={"question": "q"})
            assert not fut.done()
            gate.set()
            assert fut.result(5).status_code == 200


def test_warmup_failed_result_marks_failed():
    cfg = Settings(_env_file=None, agent_warmup=True)
    with TestClient(create_app(settings=cfg, agent_factory=lambda: WarmAgent(ok=False))) as client:
        _wait_status(client, "failed")


def test_warmup_build_failure_retries_lazily():
    calls = []

    def factory():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("no db")
        return FakeAgent()

    cfg = Settings(_env_file=None, agent_warmup=True)
    with TestClient(create_app(settings=cfg, agent_factory=factory)) as client:
        _wait_status(client, "failed")
        assert client.post("/ask", json={"question": "q"}).status_code == 200
    assert len(calls) == 2


def test_warmup_skipped_for_agent_without_warmup():
    cfg = Settings(_env_file=None, agent_warmup=True)
    with TestClient(create_app(settings=cfg, agent_factory=FakeAgent)) as client:
        _wait_status(client, "done")


def test_default_factory_passes_api_trace_tags(settings, monkeypatch):
    seen = {}

    def fake_from_settings(cfg, **kw):
        seen.update(kw)
        return FakeAgent()

    monkeypatch.setattr("warehouse_agent.agent.Agent.from_settings", fake_from_settings)
    with TestClient(create_app(settings=settings)) as client:
        assert client.post("/ask", json={"question": "hi"}).status_code == 200
    assert seen["trace_tags"] == ("api",)
