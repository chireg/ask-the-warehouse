"""Run the local warehouse chat with `uv run streamlit run scripts/chat.py`."""

from __future__ import annotations

import base64
import hashlib
import re
from decimal import Decimal
from html import escape
from pathlib import Path

import httpx
import streamlit as st

from warehouse_agent.config import Settings, get_settings

GMV_QUESTION = "What was total GMV, and how is GMV defined?"
CURRENCY = re.compile(r"R\$\s*(-?\d[\d.,]*[.,]\d{2})(?![\d,.]\d)")
SOURCE_TITLES = {"sql": "SQL result", "knowledge": "Knowledge base", "review": "Customer review"}


def example_turn() -> dict:
    """Build the sample from the verified Olist GMV result and metric definition."""
    query = (
        "SELECT SUM(i.price) AS total_gmv\n"
        "FROM order_items i\n"
        "JOIN orders o USING (order_id)\n"
        "WHERE o.order_status NOT IN ('canceled', 'unavailable');"
    )
    sql_citation = "sql:" + hashlib.sha256(query.encode()).hexdigest()[:12]
    knowledge_citation = "knowledge:metrics.md#GMV (gross merchandise value)"
    definition = "GMV sums item prices. It excludes freight and orders marked canceled or unavailable."
    return {
        "example": True,
        "question": GMV_QUESTION,
        "result": {
            "answer": f"R$13,494,400.74 [S1]\n\n{definition} [K1]",
            "status": "answered",
            "citations": [
                {"ref": "S1", "kind": "sql", "citation": sql_citation},
                {"ref": "K1", "kind": "knowledge", "citation": knowledge_citation},
            ],
            "evidence": [
                {
                    "ref": "K1",
                    "text": definition,
                    "data": {"file": "metrics.md", "section": "GMV definition"},
                }
            ],
            "sql": {
                "sql": query,
                "columns": ["total_gmv"],
                "rows": [[13494400.74]],
                "row_count": 1,
                "ok": True,
                "citation": sql_citation,
            },
        },
    }


@st.cache_data(show_spinner=False)
def wallpaper_css(image: bytes) -> str:
    encoded = base64.b64encode(image).decode("ascii")
    return f'<style>:root {{ --glass-wallpaper: url("data:image/webp;base64,{encoded}"); }}</style>'


def load_style() -> None:
    css = Path(__file__).with_name("chat.css")
    if css.is_file():
        st.html(css)
    image = css.with_name("chat-background.webp")
    if image.is_file():
        st.html(wallpaper_css(image.read_bytes()))


def ask(question: str, history: list[dict], settings: Settings) -> dict:
    response = httpx.post(
        f"{settings.api_base_url.rstrip('/')}/ask",
        json={"question": question, "history": history},
        timeout=settings.api_timeout_seconds,
    )
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
        raise ValueError("The warehouse API returned an invalid answer.")
    return result


def sql_scalar(sql: dict):
    rows = sql.get("rows", [])
    if sql.get("ok") and not sql.get("truncated") and len(rows) == 1 and len(rows[0]) == 1:
        return rows[0][0]
    return None


def currency_metric(result: dict) -> tuple[str, str] | None:
    """Feature one BRL figure when the cited SQL directly corroborates it."""
    if result.get("status") != "answered" or result.get("checks", {}).get("unsupported_numbers"):
        return None
    sql = result.get("sql") or {}
    value = sql_scalar(sql)
    if type(value) not in (int, float):
        return None
    sql_citation = next(
        (entry for entry in result.get("citations", []) if entry["kind"] == "sql"
         and entry["citation"] == sql.get("citation")),
        None,
    )
    amounts = list(CURRENCY.finditer(result["answer"]))
    if sql_citation is None or len(amounts) != 1:
        return None
    ref = f"[{sql_citation['ref']}]"
    match = amounts[0]
    if not result["answer"][match.end():].lstrip("* ").startswith(ref):
        return None
    raw = match[1]
    try:
        amount = Decimal(raw[:-3].replace(",", "").replace(".", "") + "." + raw[-2:])
        sql_amount = Decimal(str(value)).quantize(Decimal("0.01"))
    except ArithmeticError:
        return None
    if amount != sql_amount:
        return None
    return match[0], ref


def show_sql(sql: dict, metric: tuple[str, str] | None) -> None:
    if sql.get("error"):
        st.error(sql["error"])
    for warning in sql.get("warnings", []):
        st.warning(warning)
    if sql.get("ok"):
        scalar = sql_scalar(sql)
        if scalar is not None:
            label = sql["columns"][0]
            if label.lower() == "total_gmv" and metric:
                label = "Total GMV (BRL)"
            value = metric[0].removeprefix("R$").strip() if metric else str(scalar)
            st.html(
                '<dl class="glass-sql-scalar">'
                f"<dt>{escape(label)}</dt><dd>{escape(value)}</dd></dl>"
            )
        elif sql["rows"]:
            st.dataframe(
                sql["rows"],
                column_config=dict(enumerate(sql["columns"])),
                hide_index=True,
            )
        else:
            st.caption("No rows returned.")
        if sql.get("truncated"):
            st.caption(f"Result capped at {sql['row_count']} rows.")
    if sql.get("sql"):
        st.markdown("**Query**")
        st.code(sql["sql"], language="sql", wrap_lines=True)
    if sql.get("notes"):
        st.caption(sql["notes"])


def show_sources(result: dict) -> None:
    sql = result.get("sql")
    metric = currency_metric(result)
    citations = result.get("citations", [])
    evidence = {item["ref"]: item for item in result.get("evidence", [])}
    for citation in citations:
        ref, kind = citation["ref"], citation["kind"]
        item = evidence.get(ref)
        data = item.get("data", {}) if item else {}
        title = data.get("section") or SOURCE_TITLES[kind]
        with st.expander(f":blue[**{ref}**] **{title}**", expanded=kind == "sql"):
            if kind == "sql" and sql:
                show_sql(sql, metric)
            else:
                st.caption(data.get("file") or citation["citation"])
                if item:
                    st.text(item["text"])
    if sql and not any(citation["kind"] == "sql" for citation in citations):
        with st.expander("SQL details"):
            show_sql(sql, metric)
    elif not citations:
        st.caption("No sources were cited in this answer.")


def show_answer(result: dict, sources_selected: bool) -> None:
    with st.chat_message("assistant"):
        st.html(
            '<div class="glass-warehouse"><span class="glass-warehouse-mark" aria-hidden="true">'
            "</span>Warehouse</div>"
        )
        answer = result["answer"]
        if metric := currency_metric(result):
            amount, ref = metric
            ref_html = f'<span class="glass-ref">{escape(ref)}</span>'
            if sources_selected:
                ref_html = f'<a class="glass-ref" href="#warehouse-sources">{escape(ref)}</a>'
            st.html(
                '<div class="glass-metric">'
                f"{escape(amount)} {ref_html}</div>"
            )
            answer = answer.removeprefix(f"{amount} {ref}\n\n")
        if answer:
            if sources_selected:
                for citation in result.get("citations", []):
                    ref = citation["ref"]
                    answer = answer.replace(f"[{ref}]", f"[\\[{ref}\\]](#warehouse-sources)")
            st.markdown(answer)
        if result.get("status") == "partial":
            st.warning("This answer is partial.")
        if result.get("error"):
            st.error(result["error"])
        elif result.get("status") == "error":
            st.error("The agent could not answer this question.")
        for warning in result.get("warnings", []):
            st.warning(warning)


def run_question(question: str, turns: list[dict], settings: Settings) -> None:
    history = [
        {"question": turn["question"], "answer": turn["result"]["answer"]}
        for turn in turns
        if turn["result"].get("status") != "error"
    ]
    limit = settings.agent_history_turns
    history = history[-limit:] if limit else []
    with st.chat_message("user"):
        st.text(question)
    try:
        with st.spinner("Asking the warehouse…"):
            result = ask(question, history, settings)
    except httpx.TimeoutException:
        st.error("The warehouse API took too long to respond. Try again.")
        return
    except httpx.RequestError:
        st.error("The warehouse API is unreachable. Check that the API server is running.")
        return
    except httpx.HTTPStatusError as error:
        st.error(f"The warehouse API could not complete the request (HTTP {error.response.status_code}).")
        return
    except ValueError:
        st.error("The warehouse API returned an invalid answer.")
        return

    st.session_state.source_turn = len(turns)
    turns.append({"question": question, "result": result})
    st.rerun()


def main() -> None:
    settings = get_settings()
    st.set_page_config(page_title="Ask the Data Warehouse", layout="wide")
    load_style()
    if "turns" not in st.session_state:
        st.session_state.turns = [example_turn()]
    turns = st.session_state.turns
    st.session_state.setdefault("source_turn", len(turns) - 1)

    with st.container(key="topbar"):
        brand, actions = st.columns([5, 1], vertical_alignment="center")
        with brand:
            st.html(
                '<h1 class="glass-brand"><span class="glass-brand-mark" aria-hidden="true">'
                "</span>Ask the Data Warehouse</h1>"
            )
        with actions:
            if st.button("New chat", key="new_chat", icon=":material/add:", width="stretch"):
                turns.clear()
                st.session_state.source_turn = -1
                st.rerun()

    with st.container(key="workspace"):
        chat, side = st.columns([7, 5], gap="medium")
        with chat:
            conversation = st.container(key="conversation")
            with conversation:
                st.html(
                    '<div class="glass-breadcrumb"><strong>Olist marketplace</strong>'
                    '<span aria-hidden="true">/</span>Conversation</div>'
                )
                starter = not turns and st.button(GMV_QUESTION, key="starter")
                for index, turn in enumerate(turns):
                    if turn.get("example"):
                        st.html('<div class="glass-example">Example conversation</div>')
                    with st.chat_message("user"):
                        st.text(turn["question"])
                    selected = index == st.session_state.source_turn
                    show_answer(turn["result"], selected)
                    if selected:
                        st.html(
                            '<a class="glass-source-jump" href="#warehouse-sources">View sources</a>'
                        )
                    elif st.button("View sources", key=f"source_{index}"):
                        st.session_state.source_turn = index
                        st.rerun()
            with st.container(key="composer"):
                submitted = st.chat_input(
                    "Ask about orders, reviews, or delivery…",
                    max_chars=settings.agent_max_question_chars,
                )
            question = GMV_QUESTION if starter else (submitted or "").strip()
            if question:
                with conversation:
                    run_question(question, turns, settings)

        with side, st.container(key="sources"):
            st.header("Sources", anchor="warehouse-sources")
            if turns:
                show_sources(turns[st.session_state.source_turn]["result"])
            else:
                st.caption("Citations and SQL results will appear here after you ask a question.")


if __name__ == "__main__":
    main()
