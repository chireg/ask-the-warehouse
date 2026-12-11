"""Langfuse tracer for agent runs (SDK v4, OTel based).

Every child observation is created from an explicit parent object, never from the "current
span" context, so it is safe with LangGraph threads and FastAPI workers. All calls only
enqueue in memory; export runs on Langfuse's background threads. Every public method
swallows and logs its exceptions, so tracing can never break or slow an answer.

`langfuse` is imported lazily inside `build_tracer`, never at module import.
"""

from __future__ import annotations

import contextlib
import logging
import re
import threading
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from warehouse_agent.config import Settings

log = logging.getLogger(__name__)

NODE_TYPES = {
    "plan": "chain",
    "sql": "tool",
    "retrieve": "retriever",
    "answer": "chain",
    "check": "guardrail",
    "finish": "span",
}
MAX_RUNS = 200
_TRACE_ID = re.compile(r"^[0-9a-f]{32}$")
_WARN_EVERY_S = 60.0


class ScoreSink(Protocol):
    def score(
        self,
        trace_id: str,
        name: str,
        value: float,
        *,
        data_type: Literal["NUMERIC", "BOOLEAN"] = "NUMERIC",
        comment: str | None = None,
    ) -> None: ...


@dataclass
class _Run:
    root: Any
    nodes: dict[str, Any] = field(default_factory=dict)
    gens: list[tuple[str, Any]] = field(default_factory=list)  # (node, generation), open


def _clip(obj: Any, max_chars: int) -> Any:
    """Recursively truncate long strings; other values pass through."""
    if isinstance(obj, str):
        if len(obj) > max_chars:
            return obj[:max_chars] + f"…[truncated {len(obj) - max_chars} chars]"
        return obj
    if isinstance(obj, Mapping):
        return {k: _clip(v, max_chars) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clip(v, max_chars) for v in obj]
    return obj


def _meta_str(meta: Mapping[str, object]) -> dict[str, str]:
    """Propagated metadata values must be strings of at most 200 chars (SDK v4 rule)."""
    return {str(k): str(v)[:200] for k, v in meta.items() if v is not None}


class LangfuseTracer:
    def __init__(
        self,
        client: Any,
        *,
        propagate: Callable[..., AbstractContextManager] | None = None,
        tags: Sequence[str] = ("agent",),
        trace_name: str = "ask",
        session_id: str | None = None,
        metadata: Mapping[str, object] | None = None,
        capture_content: bool = True,
        max_chars: int = 20_000,
        shutdown_timeout: float = 5.0,
        _runs: dict | None = None,
        _lock: Any = None,
        _state: dict | None = None,
    ):
        self.client = client
        self._propagate = propagate
        self.tags = list(tags)
        self.trace_name = trace_name
        self.session_id = session_id
        self.metadata = dict(metadata or {})
        self.capture_content = capture_content
        self.max_chars = max_chars
        self.shutdown_timeout = shutdown_timeout
        self._runs: dict[str, _Run] = _runs if _runs is not None else {}
        self._lock = _lock if _lock is not None else threading.RLock()
        # shared between bound copies: closed flag and warning rate limiter
        self._state = _state if _state is not None else {"closed": False, "warned": {}}

    # ---- helpers -------------------------------------------------------------------

    def bind(
        self,
        *,
        tags: Sequence[str] = (),
        trace_name: str | None = None,
        session_id: str | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> LangfuseTracer:
        return LangfuseTracer(
            self.client,
            propagate=self._propagate,
            tags=[*self.tags, *tags],
            trace_name=trace_name or self.trace_name,
            session_id=session_id if session_id is not None else self.session_id,
            metadata={**self.metadata, **(metadata or {})},
            capture_content=self.capture_content,
            max_chars=self.max_chars,
            shutdown_timeout=self.shutdown_timeout,
            _runs=self._runs,
            _lock=self._lock,
            _state=self._state,
        )

    def _warn(self, method: str, exc: Exception) -> None:
        now = time.monotonic()
        warned: dict = self._state["warned"]
        last = warned.get(method)
        if last is None or now - last >= _WARN_EVERY_S:
            warned[method] = now
            log.warning("langfuse tracer.%s failed; ignoring: %r", method, exc)

    def _text(self, s: Any) -> Any:
        """A content string: clipped, or replaced by its length when capture is off."""
        if not self.capture_content:
            return {"chars": len(s) if isinstance(s, str) else len(str(s))}
        return _clip(s, self.max_chars)

    def _data(self, obj: Any) -> Any:
        """A structured payload: clipped, or reduced to its length when capture is off."""
        if not self.capture_content:
            return {"chars": len(str(obj))}
        return _clip(obj, self.max_chars)

    def _prop(self, **kw):
        kw = {k: v for k, v in kw.items() if v}
        if self._propagate is None:
            return contextlib.nullcontext()
        return self._propagate(**kw)

    def _end(self, obs: Any, **update) -> None:
        try:
            if update:
                obs.update(**update)
        finally:
            obs.end()

    def _end_leftovers(self, run: _Run, only_node: str | None = None) -> None:
        for node, gen in list(run.gens):
            if only_node is None or node == only_node:
                run.gens.remove((node, gen))
                with contextlib.suppress(Exception):
                    self._end(gen, level="WARNING", status_message="ended without llm_call")
        if only_node is None:
            for name, obs in list(run.nodes.items()):
                del run.nodes[name]
                with contextlib.suppress(Exception):
                    self._end(obs, level="WARNING", status_message="ended without node event")

    def _open_node(self, run: _Run, name: str) -> Any:
        return run.root.start_observation(name=name, as_type=NODE_TYPES.get(name, "span"))

    # ---- Tracer protocol -----------------------------------------------------------

    def start_run(self, run_id: str, question: str, metadata: dict) -> None:
        try:
            kw: dict[str, Any] = {
                "name": self.trace_name,
                "as_type": "agent",
                "input": {"question": self._text(question)},
                "metadata": self._data(dict(metadata or {})),
            }
            if _TRACE_ID.match(run_id or ""):
                kw["trace_context"] = {"trace_id": run_id}
            meta = _meta_str({**self.metadata})
            with self._prop(
                tags=list(self.tags),
                trace_name=self.trace_name,
                session_id=self.session_id,
                metadata=meta,
            ):
                root = self.client.start_observation(**kw)
            with self._lock:
                self._runs[run_id] = _Run(root=root)
                while len(self._runs) > MAX_RUNS:
                    oldest = next(iter(self._runs))
                    old = self._runs.pop(oldest)
                    with contextlib.suppress(Exception):
                        self._end_leftovers(old)
                        self._end(old.root, level="WARNING", status_message="evicted")
        except Exception as e:
            self._warn("start_run", e)

    def node_start(self, run_id: str, name: str) -> None:
        try:
            with self._lock:
                run = self._runs.get(run_id)
                if run is None:
                    return
                run.nodes[name] = self._open_node(run, name)
        except Exception as e:
            self._warn("node_start", e)

    def node(
        self, run_id: str, name: str, input: dict, output: dict, ms: float, error: str | None
    ) -> None:
        try:
            with self._lock:
                run = self._runs.get(run_id)
                if run is None:
                    return
                obs = run.nodes.pop(name, None)
                self._end_leftovers(run, only_node=name)
            if obs is None:  # no node_start: still record it
                obs = self._open_node(run, name)
            upd: dict[str, Any] = {
                "input": self._data(input),
                "output": self._data(output),
                "metadata": {"ms": round(float(ms), 1)},
            }
            if error:
                upd["level"] = "ERROR"
                upd["status_message"] = str(error)[:500]
            self._end(obs, **upd)
        except Exception as e:
            self._warn("node", e)

    def llm_start(self, run_id: str, node: str, system: str, prompt: str, model: str) -> None:
        try:
            with self._lock:
                run = self._runs.get(run_id)
                if run is None:
                    return
                run.gens.append((node, self._open_gen(run, node, system, prompt, model)))
        except Exception as e:
            self._warn("llm_start", e)

    def _open_gen(self, run: _Run, node: str, system: str, prompt: str, model: str) -> Any:
        parent = run.nodes.get(node, run.root)
        return parent.start_observation(
            name=f"{node}.llm",
            as_type="generation",
            model=model,
            input=[
                {"role": "system", "content": self._text(system)},
                {"role": "user", "content": self._text(prompt)},
            ],
        )

    def llm_call(self, run_id, node, system, prompt, response, call) -> None:
        try:
            with self._lock:
                run = self._runs.get(run_id)
                if run is None:
                    return
                gen = None
                for i in range(len(run.gens) - 1, -1, -1):
                    if run.gens[i][0] == node:
                        gen = run.gens.pop(i)[1]
                        break
                if gen is None:  # no llm_start: still record it
                    gen = self._open_gen(run, node, system, prompt, call.model)
            meta = {
                "ok": call.ok,
                "ms": round(float(call.ms), 1),
                "retries": call.retries,
                "retry_reasons": list(call.retry_reasons),
                "retry_wait_ms": call.retry_wait_ms,
            }
            upd: dict[str, Any] = {"model": call.model, "metadata": meta}
            if response is not None:
                upd["output"] = (
                    self._data(response.data)
                    if response.data is not None
                    else self._text(response.text)
                )
            usage = {}
            if call.input_tokens is not None:
                usage["input"] = call.input_tokens
            if call.output_tokens is not None:
                usage["output"] = call.output_tokens
            if usage:
                upd["usage_details"] = usage
            if not call.ok:
                upd["level"] = "ERROR"
                upd["status_message"] = str(call.error or "llm call failed")[:500]
            self._end(gen, **upd)
        except Exception as e:
            self._warn("llm_call", e)

    def end_run(self, run_id: str, result: dict) -> None:
        try:
            with self._lock:
                run = self._runs.pop(run_id, None)
            if run is None:
                return
            self._end_leftovers(run)
            result = result or {}
            route, status = result.get("route"), result.get("status")
            tags = [f"route:{route}"] if route else []
            if status:
                tags.append(f"status:{status}")
            if tags:
                with self._prop(tags=tags):
                    run.root.start_observation(name="result", as_type="span").end()
            output = {
                "answer": self._text(result.get("answer", "")),
                "status": status,
                "citations": self._data(result.get("citations", [])),
                "checks": self._data(result.get("checks", {})),
            }
            if "plan" in result and "answer" not in result:  # plan_only runs
                output["plan"] = self._data(result.get("plan"))
            keys = (
                "route", "status", "llm_calls", "llm_retries", "llm_retry_wait_ms",
                "input_tokens", "output_tokens", "elapsed_ms", "warnings", "error",
            )  # fmt: skip
            meta = self._data({k: result[k] for k in keys if k in result})
            upd: dict[str, Any] = {"output": output, "metadata": meta}
            if result.get("error"):
                upd["level"] = "ERROR"
                upd["status_message"] = str(result["error"])[:500]
            run.root.update(**upd)
            with contextlib.suppress(Exception), warnings.catch_warnings():
                warnings.simplefilter("ignore")  # deprecated in v4, may vanish later
                run.root.set_trace_io(output=output)
            run.root.end()
        except Exception as e:
            self._warn("end_run", e)

    # ---- scores, flush, close ------------------------------------------------------

    def score(
        self,
        trace_id: str,
        name: str,
        value: float | bool,
        *,
        data_type: Literal["NUMERIC", "BOOLEAN"] = "NUMERIC",
        comment: str | None = None,
    ) -> None:
        try:
            if isinstance(value, bool):
                value, data_type = (1.0 if value else 0.0), "BOOLEAN"
            self.client.create_score(
                name=name,
                value=float(value),
                trace_id=trace_id,
                data_type=data_type,
                comment=comment,
            )
        except Exception as e:
            self._warn("score", e)

    def _bounded(self, fn: Callable[[], Any], timeout: float) -> bool:
        """Run fn in a daemon thread; True if it finished within timeout."""
        done = threading.Event()

        def run() -> None:
            try:
                fn()
            except Exception as e:
                self._warn("flush", e)
            finally:
                done.set()

        threading.Thread(target=run, daemon=True, name="langfuse-flush").start()
        return done.wait(timeout)

    def flush(self, timeout: float | None = None) -> bool:
        try:
            t = self.shutdown_timeout if timeout is None else timeout
            return self._bounded(self.client.flush, t)
        except Exception as e:
            self._warn("flush", e)
            return False

    def close(self) -> None:
        try:
            with self._lock:
                if self._state["closed"]:
                    return
                self._state["closed"] = True
            self._bounded(self.client.shutdown, self.shutdown_timeout)
        except Exception as e:
            self._warn("close", e)


def _default_probe(host: str, timeout: float) -> bool:
    import httpx

    try:
        r = httpx.get(f"{host.rstrip('/')}/api/public/health", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def build_tracer(
    s: Settings,
    *,
    tags: Sequence[str] = (),
    client: Any = None,
    probe: Callable[[str, float], bool] | None = None,
) -> LangfuseTracer | None:
    """Build a LangfuseTracer, or None (with a warning) when tracing is off or unusable."""
    if s.tracing == "none":
        return None
    try:
        secret = s.langfuse_secret_key.get_secret_value() if s.langfuse_secret_key else None
        if not s.langfuse_public_key or not secret:
            log.warning("tracing disabled: LANGFUSE_PUBLIC_KEY/SECRET_KEY not set")
            return None
        if s.langfuse_probe_timeout_seconds > 0:
            ok = (probe or _default_probe)(s.langfuse_host, s.langfuse_probe_timeout_seconds)
            if not ok:
                log.warning("tracing disabled: Langfuse unreachable at %s", s.langfuse_host)
                return None
        from langfuse import Langfuse, propagate_attributes

        if client is None:
            client = Langfuse(
                public_key=s.langfuse_public_key,
                secret_key=secret,
                base_url=s.langfuse_host,
                timeout=s.langfuse_timeout_seconds,
                flush_interval=s.langfuse_flush_interval_seconds,
                environment=s.langfuse_environment,
                sample_rate=s.langfuse_sample_rate,
                tracing_enabled=True,
            )
        return LangfuseTracer(
            client,
            propagate=propagate_attributes,
            tags=("agent", *tags),
            capture_content=s.tracing_capture_content,
            max_chars=s.tracing_max_field_chars,
            shutdown_timeout=s.langfuse_shutdown_timeout_seconds,
        )
    except Exception as e:
        log.warning("tracing disabled: %s during setup", type(e).__name__)
        return None
