"""HTTP entry point for the warehouse agent."""

import logging
import threading
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from typing import Annotated, Protocol

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictStr

from warehouse_agent.agent.types import AgentResult, Turn
from warehouse_agent.config import Settings, get_settings

logger = logging.getLogger(__name__)


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


NonBlankText = Annotated[StrictStr, AfterValidator(_nonblank)]


class HistoryTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: NonBlankText
    answer: NonBlankText


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: NonBlankText
    history: list[HistoryTurn] = Field(default_factory=list)


class AgentLike(Protocol):
    def ask(self, question: str, history: Sequence[Turn]) -> AgentResult: ...

    # Optional: `warmup() -> dict` is called via getattr when present.

    def close(self) -> None: ...


def create_app(
    *,
    settings: Settings | None = None,
    agent_factory: Callable[[], AgentLike] | None = None,
) -> FastAPI:
    config = settings if settings is not None else get_settings()
    agent: AgentLike | None = None
    lock = threading.Lock()
    warm: dict = {"status": "disabled", "ms": None, "error": None}
    warm_thread: threading.Thread | None = None

    def _warm() -> None:
        nonlocal agent
        try:
            with lock:
                if agent is None:
                    agent = build_agent()
                fn = getattr(agent, "warmup", None)
                outcome = fn() if callable(fn) else {"ok": True, "ms": 0.0}
            warm["ms"] = outcome.get("ms")
            if outcome.get("ok"):
                warm["status"] = "done"
            else:
                warm["error"] = outcome.get("error")
                warm["status"] = "failed"
                logger.warning("Agent warm-up failed: %s", warm["error"])
        except Exception as e:
            logger.exception("Agent warm-up failed")
            warm["error"] = f"{type(e).__name__}: {e}"[:300]
            warm["status"] = "failed"

    def build_agent() -> AgentLike:
        if agent_factory is not None:
            return agent_factory()

        from warehouse_agent.agent import Agent

        return Agent.from_settings(config, trace_tags=("api",))

    def close_agent() -> None:
        nonlocal agent
        with lock:
            if agent is not None:
                try:
                    agent.close()
                finally:
                    agent = None

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        nonlocal warm_thread
        if config.agent_warmup:
            warm["status"] = "pending"
            warm_thread = threading.Thread(target=_warm, daemon=True, name="agent-warmup")
            warm_thread.start()
        try:
            yield
        finally:
            if warm_thread is not None:
                await run_in_threadpool(warm_thread.join, 1.0)
            await run_in_threadpool(close_agent)

    app = FastAPI(title="Ask the Data Warehouse", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "warmup": warm["status"], "warmup_ms": warm["ms"]}

    @app.post("/ask")
    def ask(request: AskRequest) -> dict:
        nonlocal agent
        limit = config.agent_max_question_chars
        if len(request.question) > limit:
            raise HTTPException(422, f"Question too long (max {limit} characters)")

        history = [Turn(turn.question, turn.answer) for turn in request.history]
        with lock:
            if agent is None:
                try:
                    agent = build_agent()
                except Exception:
                    logger.exception("Failed to initialize the warehouse agent")
                    raise HTTPException(503, "The warehouse agent is unavailable") from None
            try:
                return agent.ask(request.question, history).to_dict()
            except Exception:
                logger.exception("Unexpected warehouse agent failure")
                raise HTTPException(500, "The warehouse agent could not complete the request") from None

    return app


app = create_app()
