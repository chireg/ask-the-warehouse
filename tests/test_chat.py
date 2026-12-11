from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from warehouse_agent.agent.types import AgentResult, Evidence
from warehouse_agent.config import get_settings
from warehouse_agent.sql.tool import SqlResult


CHAT_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "chat.py"


@pytest.fixture(autouse=True)
def chat_settings(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://warehouse.test:8000/")
    monkeypatch.setenv("API_TIMEOUT_SECONDS", "42")
    monkeypatch.setenv("AGENT_HISTORY_TURNS", "1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def submit(app, question):
    app.chat_input[0].set_value(question).run()
    assert not app.exception


def new_chat():
    app = AppTest.from_file(CHAT_SCRIPT, default_timeout=15).run()
    app.button(key="new_chat").click().run()
    assert not app.chat_message
    return app


def test_chat_renders_answer_and_evidence_and_bounds_history(monkeypatch):
    requests = []
    sql = SqlResult(
        "How many orders?",
        "SELECT count(*) AS orders FROM orders",
        columns=["orders"],
        rows=[[99441]],
        row_count=1,
    )

    def post(url, *, json, timeout):
        requests.append(json)
        assert url == "http://warehouse.test:8000/ask"
        assert timeout == 42
        result = AgentResult(
            run_id="fake-run",
            question=json["question"],
            answer=f"Answer to {json['question']} [S1]",
            status="partial",
            citations=[{"ref": "S1", "kind": "sql", "citation": sql.citation()}],
            evidence=[
                Evidence("S1", "sql", sql.citation(), "99441 orders"),
                Evidence("K1", "knowledge", "knowledge:other", "Uncited evidence"),
            ],
            sql=sql.to_dict(),
            warnings=["Some data was unavailable."],
        )
        return httpx.Response(200, json=result.to_dict(), request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    app = new_chat()
    assert requests == []

    submit(app, "  How many orders?  ")
    assert [message.name for message in app.chat_message] == ["user", "assistant"]
    assert app.markdown[0].value == "Answer to How many orders? [\\[S1\\]](#warehouse-sources)"
    assert len(app.expander) == 1
    assert "SQL result" in app.expander[0].label
    assert "Uncited evidence" not in [element.value for element in app.text]
    assert app.code[0].value == sql.sql
    assert any("99441" in item.proto.body for item in app.get("html"))
    assert [warning.value for warning in app.warning] == [
        "This answer is partial.",
        "Some data was unavailable.",
    ]

    app.run()
    assert len(requests) == 1
    assert len(app.chat_message) == 2
    submit(app, "How many arrived late?")
    submit(app, "And for São Paulo?")
    assert requests == [
        {"question": "How many orders?", "history": []},
        {
            "question": "How many arrived late?",
            "history": [{"question": "How many orders?", "answer": "Answer to How many orders? [S1]"}],
        },
        {
            "question": "And for São Paulo?",
            "history": [
                {
                    "question": "How many arrived late?",
                    "answer": "Answer to How many arrived late? [S1]",
                }
            ],
        },
    ]
    app.button(key="new_chat").click().run()
    assert not app.chat_message
    assert app.session_state["turns"] == []
    assert len(requests) == 3


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("connection", "unreachable"),
        ("timeout", "took too long"),
        ("status", "HTTP 503"),
        ("malformed", "invalid answer"),
    ],
)
def test_failed_request_preserves_completed_turns(monkeypatch, failure, message):
    requests = []

    def post(url, *, json, timeout):
        requests.append(json)
        request = httpx.Request("POST", url)
        if len(requests) == 2:
            if failure == "connection":
                raise httpx.ConnectError("connection refused", request=request)
            if failure == "timeout":
                raise httpx.ReadTimeout("timed out", request=request)
            if failure == "status":
                return httpx.Response(503, request=request)
            return httpx.Response(200, json=[], request=request)
        result = AgentResult(
            run_id="fake-run", question=json["question"], answer="Completed answer", status="answered"
        )
        return httpx.Response(200, json=result.to_dict(), request=request)

    monkeypatch.setattr(httpx, "post", post)
    app = new_chat()
    submit(app, "First question")
    submit(app, "Second question")
    assert message in app.error[0].value
    app.run()
    assert len(requests) == 2
    assert [element.value for element in app.text] == ["First question"]
    assert [element.value for element in app.markdown] == ["Completed answer"]


def test_zero_history_and_whitespace_submission(monkeypatch):
    monkeypatch.setenv("AGENT_HISTORY_TURNS", "0")
    requests = []

    def post(url, *, json, timeout):
        requests.append(json)
        result = AgentResult(
            run_id="fake-run", question=json["question"], answer="Which state?", status="clarify"
        )
        return httpx.Response(200, json=result.to_dict(), request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    app = new_chat()
    submit(app, "   ")
    assert requests == []
    submit(app, "How many orders?")
    submit(app, "São Paulo")
    assert requests == [
        {"question": "How many orders?", "history": []},
        {"question": "São Paulo", "history": []},
    ]


def test_example_is_offline_and_sources_can_switch_to_an_earlier_turn(monkeypatch):
    requests = []

    def post(url, *, json, timeout):
        requests.append(json)
        result = AgentResult(
            run_id="fake-run", question=json["question"], answer="Which state?", status="clarify"
        )
        return httpx.Response(200, json=result.to_dict(), request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    app = AppTest.from_file(CHAT_SCRIPT, default_timeout=15).run()
    assert requests == []
    assert [message.name for message in app.chat_message] == ["user", "assistant"]
    assert any("Example conversation" in item.proto.body for item in app.get("html"))
    assert any(
        "glass-metric" in item.proto.body and "US$2,428,992.13" in item.proto.body
        for item in app.get("html")
    )
    assert any(
        "Total GMV (USD)" in item.proto.body and "US$2,428,992.13" in item.proto.body
        for item in app.get("html")
    )
    assert not any("R$" in item.proto.body for item in app.get("html"))
    assert "13,494,400.74" not in app.markdown[0].value
    assert ["SQL result" in panel.label for panel in app.expander] == [True, False]

    submit(app, "What about São Paulo?")
    assert requests[0]["history"][0]["question"] == "What was total GMV, and how is GMV defined?"
    assert "13,494,400.74" in requests[0]["history"][0]["answer"]
    assert len(app.chat_message) == 4
    assert not app.expander
    app.button(key="source_0").click().run()
    assert len(requests) == 1
    assert len(app.chat_message) == 4
    assert [element.value for element in app.text].count("What about São Paulo?") == 1
    assert len(app.expander) == 2

    app.button(key="new_chat").click().run()
    assert not app.chat_message
    assert app.button(key="starter").label == "What was total GMV, and how is GMV defined?"
    assert len(requests) == 1
    app.button(key="starter").click().run()
    assert requests[1]["history"] == []
    assert len(app.chat_message) == 2


@pytest.mark.parametrize(
    "answer",
    [
        "R$13,494,400.00 [S1]",
        "R$13,494,400.74 [S1] compared with R$10.00 [S1]",
        "R$13,494,400.74 [K1]",
    ],
)
def test_metric_requires_one_corroborated_currency_value(monkeypatch, answer):
    sql = SqlResult(
        "What was total GMV?",
        "SELECT SUM(price) FROM order_items",
        columns=["total_gmv"],
        rows=[[13494400.74]],
        row_count=1,
    )

    def post(url, *, json, timeout):
        result = AgentResult(
            run_id="fake-run",
            question=json["question"],
            answer=answer,
            status="answered",
            citations=[{"ref": "S1", "kind": "sql", "citation": sql.citation()}],
            sql=sql.to_dict(),
        )
        return httpx.Response(200, json=result.to_dict(), request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    app = new_chat()
    submit(app, "What was total GMV?")
    assert all('<div class="glass-metric">' not in item.proto.body for item in app.get("html"))


def test_answer_money_is_shown_in_usd_but_history_stays_brl(monkeypatch):
    monkeypatch.setenv("USD_PER_BRL", "0.2")
    get_settings.cache_clear()
    requests = []

    def post(url, *, json, timeout):
        requests.append(json)
        result = AgentResult(
            run_id="fake-run",
            question=json["question"],
            answer="SP sold R$1.000,00 and RJ sold R$ 250.50 in total.",
            status="answered",
        )
        return httpx.Response(200, json=result.to_dict(), request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    app = new_chat()
    submit(app, "Sales by state?")
    shown = app.markdown[-1].value
    assert "US$200.00" in shown and "US$50.10" in shown
    assert "R$" not in shown
    submit(app, "And MG?")
    assert requests[1]["history"][0]["answer"].startswith("SP sold R$1.000,00")


def test_to_usd_rounds_half_up_and_keeps_other_text():
    from decimal import Decimal
    import importlib.util

    spec = importlib.util.spec_from_file_location("chat_script", CHAT_SCRIPT)
    chat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat)
    assert chat.usd(Decimal("0.25"), 0.18) == "US$0.05"
    assert chat.to_usd("R$13,494,400.74 [S1], 42 orders", 0.18) == "US$2,428,992.13 [S1], 42 orders"
    assert chat.to_usd("no money here", 0.18) == "no money here"
