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

# uvicorn configures only its own loggers. Show this package's INFO lines (retries,
# translation cache hits) unless the host has already set up logging.
_package_logger = logging.getLogger("warehouse_agent")
if not _package_logger.handlers and not logging.getLogger().handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s - %(message)s"))
    _package_logger.addHandler(_handler)
    _package_logger.setLevel(logging.INFO)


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


class TranslateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    texts: dict[StrictStr, NonBlankText]


class TranslatorLike(Protocol):
    def translate(self, texts: dict[str, str]) -> dict[str, str]: ...


class AgentLike(Protocol):
    def ask(self, question: str, history: Sequence[Turn]) -> AgentResult: ...

    # Optional: `warmup() -> dict` is called via getattr when present.

    def close(self) -> None: ...


def create_app(
    *,
    settings: Settings | None = None,
    agent_factory: Callable[[], AgentLike] | None = None,
    translator_factory: Callable[[], TranslatorLike] | None = None,
) -> FastAPI:
    config = settings if settings is not None else get_settings()
    agent: AgentLike | None = None
    lock = threading.Lock()
    warm: dict = {"status": "disabled", "ms": None, "error": None}
    warm_thread: threading.Thread | None = None
    translator: TranslatorLike | None = None
    translator_lock = threading.Lock()

    def get_translator() -> TranslatorLike:
        nonlocal translator
        with translator_lock:
            if translator is None:
                if translator_factory is not None:
                    translator = translator_factory()
                else:
                    from warehouse_agent.translate import Translator

                    translator = Translator.from_settings(config)
            return translator

    def prefetch(result: dict) -> None:
        """Start translating the answer's cited reviews so they are ready when shown."""
        if not (config.translate_reviews and config.translate_prefetch):
            return
        from warehouse_agent.translate import review_texts

        texts = review_texts(
            result, max_items=config.translate_max_items, max_chars=config.translate_max_chars
        )
        if not texts:
            return

        def run() -> None:
            try:
                get_translator().translate(texts)
            except Exception:
                logger.warning("Review translation prefetch failed", exc_info=True)

        threading.Thread(target=run, daemon=True, name="translate-prefetch").start()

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
                result = agent.ask(request.question, history).to_dict()
            except Exception:
                logger.exception("Unexpected warehouse agent failure")
                raise HTTPException(500, "The warehouse agent could not complete the request") from None
        prefetch(result)
        return result

    @app.post("/translate")
    def translate(request: TranslateRequest) -> dict:
        """Translate cited reviews to English for display. 1 LLM call for uncached texts."""
        if not config.translate_reviews:
            raise HTTPException(404, "Review translation is turned off")
        if not request.texts:
            return {"translations": {}}
        if len(request.texts) > config.translate_max_items:
            raise HTTPException(422, f"Too many texts (max {config.translate_max_items})")
        if any(len(text) > config.translate_max_chars for text in request.texts.values()):
            raise HTTPException(422, f"Text too long (max {config.translate_max_chars} characters)")
        try:
            active = get_translator()
        except Exception:
            logger.exception("Failed to initialize the review translator")
            raise HTTPException(503, "Review translation is unavailable") from None
        try:
            return {"translations": active.translate(dict(request.texts))}
        except Exception:
            logger.exception("Review translation failed")
            raise HTTPException(502, "Review translation failed") from None

    return app


app = create_app()
