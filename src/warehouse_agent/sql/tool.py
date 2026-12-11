"""The SQL tool: question -> guarded, read-only DuckDB query -> JSON-safe rows.

`ask` generates SQL with the LLM and repairs it once or twice on failure; `run_sql` runs SQL
you already have, with no LLM. Neither raises. Result rows are never sent to the LLM.
"""

from __future__ import annotations

import functools
import hashlib
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal

from warehouse_agent.config import Settings, get_settings
from warehouse_agent.llm import LLM, LLMError, get_llm
from warehouse_agent.sql.context import (
    SQL_OUTPUT_SCHEMA,
    ContextChunk,
    KnowledgeSource,
    build_prompt,
    describe_schema,
    disk_source,
    pinned_chunks,
    repair_block,
    retriever_source,
)
from warehouse_agent.sql.executor import connect_readonly, execute_readonly
from warehouse_agent.sql.guard import SqlValidationError, validate_sql

ErrorKind = Literal["validation", "execution", "timeout", "generation", "not_answerable", "llm"]


@dataclass
class SqlResult:
    question: str | None
    sql: str | None  # executed (guarded) SQL; on failure the last attempted SQL
    columns: list[str] = field(default_factory=list)
    rows: list[list] = field(default_factory=list)  # JSON-safe, <= max_rows
    row_count: int = 0  # len(rows)
    truncated: bool = False  # more rows existed than max_rows
    error: str | None = None
    error_kind: ErrorKind | None = None
    attempts: int = 0  # SQL attempts (LLM generations, or 1 for run_sql)
    llm_calls: int = 0  # logical LLM calls
    llm_retries: int = 0  # transport retries after 429/5xx
    elapsed_ms: float = 0.0  # wall time of the whole call
    notes: str | None = None  # model's stated definition/filters
    context_citations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.error is None

    def citation(self) -> str | None:
        if self.sql and self.ok:
            return "sql:" + hashlib.sha256(self.sql.encode()).hexdigest()[:12]
        return None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["citation"] = self.citation()
        d["ok"] = self.ok
        return d


_FENCE_START = re.compile(r"^\s*```[A-Za-z]*\s*\n?")
_FENCE_END = re.compile(r"\n?\s*```\s*$")


def _strip_fences(sql: str) -> str:
    return _FENCE_END.sub("", _FENCE_START.sub("", sql, count=1), count=1)


class SqlTool:
    def __init__(
        self,
        db_path: Path,
        llm: LLM | None = None,
        knowledge: KnowledgeSource | None = None,
        *,
        pinned: Sequence[ContextChunk] = (),
        max_rows: int = 200,
        timeout_seconds: float = 10.0,
        max_repairs: int = 1,
        context_chunks: int = 4,
        memory_limit: str = "2GB",
        max_output_tokens: int | None = None,
        owned: Sequence = (),
        fallback_knowledge: KnowledgeSource | None = None,
        warnings: Sequence[str] = (),
    ):
        self.db_path = Path(db_path)
        self.llm = llm
        self.knowledge = knowledge
        self.pinned = list(pinned)
        self.max_rows = max_rows
        self.timeout_seconds = timeout_seconds
        self.max_repairs = max_repairs
        self.context_chunks = context_chunks
        self.memory_limit = memory_limit
        self.max_output_tokens = max_output_tokens
        self.owned = list(owned)
        # Used when `knowledge` raises (e.g. Postgres down): all knowledge chunks from disk.
        self.fallback_knowledge = fallback_knowledge
        self.warnings = list(warnings)  # tool-level, copied into every result
        self._schema_text: str | None = None

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        llm: LLM | None = None,
        knowledge: KnowledgeSource | None = None,
    ) -> "SqlTool":
        s = settings or get_settings()
        llm = llm or get_llm(s)
        owned: list = []
        warnings: list[str] = []
        fallback: KnowledgeSource | None = None
        if knowledge is None:
            if s.sql_knowledge == "retriever":
                fallback = disk_source(s.knowledge_dir)
                try:
                    from warehouse_agent.retrieval import Retriever  # lazy: heavy imports

                    r = Retriever.from_settings(s)
                    knowledge = retriever_source(r)
                    owned = [r]
                except Exception as e:
                    knowledge = fallback
                    warnings.append(f"retriever unavailable, using all knowledge docs: {e}")
            elif s.sql_knowledge == "all":
                knowledge = disk_source(s.knowledge_dir)
            # "pinned": knowledge stays None
        return cls(
            s.resolve(s.duckdb_path),
            llm,
            knowledge,
            pinned=pinned_chunks(s.knowledge_dir),
            max_rows=s.sql_max_rows,
            timeout_seconds=s.sql_timeout_seconds,
            max_repairs=s.sql_max_repairs,
            context_chunks=s.sql_context_chunks,
            memory_limit=s.sql_memory_limit,
            max_output_tokens=s.llm_max_output_tokens,
            owned=owned,
            fallback_knowledge=fallback,
            warnings=warnings,
        )

    def schema_text(self) -> str:
        if self._schema_text is None:
            conn = connect_readonly(self.db_path, self.memory_limit)
            try:
                self._schema_text = describe_schema(conn)
            finally:
                conn.close()
        return self._schema_text

    def run_sql(self, sql: str) -> SqlResult:
        start = time.perf_counter()

        def ms() -> float:
            return (time.perf_counter() - start) * 1000

        try:
            try:
                g = validate_sql(sql, self.max_rows)
            except SqlValidationError as e:
                return SqlResult(
                    None, sql, error=str(e), error_kind="validation", attempts=1, elapsed_ms=ms()
                )
            ex = execute_readonly(
                self.db_path,
                g.sql,
                max_rows=self.max_rows,
                timeout_seconds=self.timeout_seconds,
                memory_limit=self.memory_limit,
            )
            return SqlResult(
                None,
                g.sql,
                columns=ex.columns,
                rows=ex.rows,
                row_count=len(ex.rows),
                truncated=ex.truncated,
                error=ex.error,
                error_kind=ex.error_kind,
                attempts=1,
                elapsed_ms=ms(),
            )
        except Exception as e:
            return SqlResult(
                None,
                sql,
                error=f"{type(e).__name__}: {str(e)[:500]}",
                error_kind="execution",
                attempts=1,
                elapsed_ms=ms(),
            )

    def _context(self, question: str) -> tuple[list[ContextChunk], list[str]]:
        chunks = list(self.pinned)
        warnings: list[str] = []
        if self.knowledge is not None and self.context_chunks > 0:
            try:
                chunks += self.knowledge(question, self.context_chunks)
            except Exception as e:
                warnings.append(f"knowledge retrieval failed: {e}")
                if self.fallback_knowledge is not None:
                    try:
                        chunks += self.fallback_knowledge(question, self.context_chunks)
                    except Exception as e2:
                        warnings.append(f"knowledge fallback failed: {e2}")
        seen: set[str] = set()
        out = []
        for c in chunks:
            if c.citation not in seen:
                seen.add(c.citation)
                out.append(c)
        return out, warnings

    def ask(self, question: str, *, llm: LLM | None = None) -> SqlResult:
        """Generate, guard and run SQL for `question`.

        `llm` overrides the tool's own LLM for this call only (e.g. a budget-wrapped LLM).
        """
        llm = llm or self.llm
        start = time.perf_counter()
        warnings = list(self.warnings)
        citations: list[str] = []
        llm_calls = 0
        llm_retries = 0

        def finish(res: SqlResult, attempts: int, notes: str | None = None) -> SqlResult:
            return replace(
                res,
                question=question,
                attempts=attempts,
                llm_calls=llm_calls,
                llm_retries=llm_retries,
                notes=notes,
                context_citations=citations,
                warnings=warnings,
                elapsed_ms=(time.perf_counter() - start) * 1000,
            )

        def fail(msg: str, kind: ErrorKind, sql: str | None = None, attempts: int = 0):
            return finish(SqlResult(question, sql, error=msg, error_kind=kind), attempts)

        if not question or not question.strip():
            return fail("empty question", "validation")
        if llm is None:
            return fail("no LLM configured", "llm")

        chunks, ctx_warnings = self._context(question)
        warnings += ctx_warnings
        citations = [c.citation for c in chunks]
        try:
            system, user = build_prompt(question, self.schema_text(), chunks)
        except Exception as e:
            return fail(f"could not read the warehouse schema: {type(e).__name__}: {e}", "execution")

        last: SqlResult | None = None
        prev_sql, prev_err = "", ""
        for attempt in range(1, self.max_repairs + 2):
            prompt = user if attempt == 1 else user + repair_block(prev_sql, prev_err)
            try:
                llm_calls += 1
                resp = llm.complete(
                    system, prompt, schema=SQL_OUTPUT_SCHEMA, max_tokens=self.max_output_tokens
                )
            except LLMError as e:
                llm_calls -= 1  # the call failed; spec counts only completed calls
                return fail(f"{e.kind}: {e.message}", "llm", sql=prev_sql or None, attempts=attempt)
            llm_retries += resp.retries

            data = resp.data
            if not isinstance(data, dict) or not isinstance(data.get("sql"), str):
                prev_sql = (resp.text or "")[:500]
                prev_err = "response was not JSON with a string 'sql' field"
                last = SqlResult(
                    question,
                    None,
                    error=prev_err,
                    error_kind="generation",
                )
                continue

            sql = _strip_fences(data["sql"]).strip()
            notes = data.get("notes") if isinstance(data.get("notes"), str) else None
            if not sql:
                return finish(
                    SqlResult(
                        question,
                        None,
                        error=notes or "the model said this cannot be answered with SQL",
                        error_kind="not_answerable",
                    ),
                    attempt,
                    notes,
                )
            res = self.run_sql(sql)
            if res.ok:
                return finish(res, attempt, notes)
            prev_sql, prev_err = sql, res.error or ""
            last = replace(res, sql=sql, notes=notes)

        assert last is not None
        return finish(last, self.max_repairs + 1, last.notes)

    def close(self) -> None:
        for o in self.owned:
            close = getattr(o, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


@functools.cache
def default_tool() -> SqlTool:
    return SqlTool.from_settings()


def ask_sql(question: str) -> SqlResult:
    return default_tool().ask(question)


def run_sql(sql: str) -> SqlResult:
    return default_tool().run_sql(sql)
