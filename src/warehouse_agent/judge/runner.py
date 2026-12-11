"""RAGAS-lite runner: two judge calls per sample, cached, budgeted, never raising per sample."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Protocol

import numpy as np

from warehouse_agent.agent.budget import CallBudget
from warehouse_agent.agent.trace import Tracer
from warehouse_agent.config import Settings
from warehouse_agent.judge import metrics as M
from warehouse_agent.judge.cache import JudgeCache
from warehouse_agent.judge.prompts import (
    CONTEXT_JUDGE_SCHEMA,
    PROMPT_VERSION,
    answer_judge_schema,
    build_answer_judge_prompt,
    build_context_judge_prompt,
)
from warehouse_agent.judge.samples import JudgeSample
from warehouse_agent.llm import LLM, LLMError

log = logging.getLogger(__name__)

ANSWER_METRICS = ("faithfulness", "answer_relevancy")
CONTEXT_METRICS = ("context_utilization", "context_recall")
METRICS = ANSWER_METRICS + CONTEXT_METRICS


class Embeds(Protocol):
    def embed_query(self, text: str) -> np.ndarray: ...


@dataclass
class SampleScores:
    id: str
    trace_id: str
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_utilization: float | None = None
    context_recall: float | None = None
    claims: list[dict] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    noncommittal: bool | None = None
    context_verdicts: list[dict] = field(default_factory=list)
    reference_claims: list[dict] = field(default_factory=list)
    llm_calls: int = 0  # live calls
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _valid_answer(d: object) -> bool:
    return (
        isinstance(d, dict)
        and isinstance(d.get("claims"), list)
        and all(isinstance(c, dict) and isinstance(c.get("supported"), bool) for c in d["claims"])
        and isinstance(d.get("questions"), list)
        and all(isinstance(q, str) for q in d["questions"])
        and isinstance(d.get("noncommittal"), bool)
    )


def _valid_context(d: object) -> bool:
    return (
        isinstance(d, dict)
        and isinstance(d.get("contexts"), list)
        and all(
            isinstance(c, dict) and isinstance(c.get("ref"), str) and isinstance(c.get("useful"), bool)
            for c in d["contexts"]
        )
        and isinstance(d.get("reference_claims"), list)
        and all(
            isinstance(c, dict) and isinstance(c.get("attributed"), bool)
            for c in d["reference_claims"]
        )
    )


class RagasJudge:
    def __init__(
        self,
        llm: LLM,
        embedder: Embeds | None,
        *,
        cache: JudgeCache,
        model_id: str,
        metrics: Sequence[str] = METRICS,
        n_questions: int = 3,
        max_claims: int = 12,
        max_tokens: int = 2048,
    ):
        unknown = set(metrics) - set(METRICS)
        if unknown:
            raise ValueError(f"unknown metrics: {sorted(unknown)}")
        self.llm = llm
        self.embedder = embedder
        self.cache = cache
        self.model_id = model_id
        self.metrics = tuple(metrics)
        self.n_questions = n_questions
        self.max_claims = max_claims
        self.max_tokens = max_tokens

    # -- which calls are needed -------------------------------------------------
    @property
    def _wants_answer(self) -> bool:
        return any(m in self.metrics for m in ANSWER_METRICS)

    @property
    def _wants_context(self) -> bool:
        return any(m in self.metrics for m in CONTEXT_METRICS)

    def calls_needed(self, sample: JudgeSample) -> int:
        return int(self._wants_answer) + int(self._wants_context)

    def _answer_request(self, sample: JudgeSample) -> tuple[str, str, dict, str]:
        system, prompt = build_answer_judge_prompt(
            sample.question, sample.answer, sample.contexts,
            n_questions=self.n_questions, max_claims=self.max_claims,
        )  # fmt: skip
        schema = answer_judge_schema(self.max_claims)
        key = JudgeCache.key(self.model_id, PROMPT_VERSION, system, prompt, schema)
        return system, prompt, schema, key

    def _context_request(self, sample: JudgeSample) -> tuple[str, str, dict, str]:
        system, prompt = build_context_judge_prompt(
            sample.question, sample.answer, sample.contexts, sample.refs, sample.reference
        )
        schema = CONTEXT_JUDGE_SCHEMA
        key = JudgeCache.key(self.model_id, PROMPT_VERSION, system, prompt, schema)
        return system, prompt, schema, key

    def uncached_calls(self, sample: JudgeSample) -> int:
        n = 0
        if self._wants_answer and not _valid_answer(self.cache.get(self._answer_request(sample)[3])):
            n += 1
        if self._wants_context and not _valid_context(self.cache.get(self._context_request(sample)[3])):
            n += 1
        return n

    # -- scoring ----------------------------------------------------------------
    def _fetch(self, out: SampleScores, budget: CallBudget, node: str, req, valid, label: str):
        """Cached or live judge data; None (with an error recorded) on failure."""
        system, prompt, schema, key = req
        cached = self.cache.get(key)
        if valid(cached):
            out.cache_hits += 1
            return cached
        resp = budget.wrap(self.llm, node).complete(
            system, prompt, schema=schema, max_tokens=self.max_tokens
        )
        out.llm_calls += 1
        out.input_tokens += resp.input_tokens or 0
        out.output_tokens += resp.output_tokens or 0
        if not valid(resp.data):
            out.errors.append(f"{label} judge: invalid output")
            return None
        self.cache.put(key, resp.data)
        return resp.data

    def score(self, sample: JudgeSample, budget: CallBudget) -> SampleScores:
        out = SampleScores(id=sample.id, trace_id=sample.trace_id)
        try:
            if self._wants_answer:
                data = self._fetch(
                    out, budget, "judge.answer", self._answer_request(sample), _valid_answer, "answer"
                )
                if data is not None:
                    self._apply_answer(out, sample, data)
            if self._wants_context:
                data = self._fetch(
                    out, budget, "judge.context", self._context_request(sample), _valid_context, "context"
                )
                if data is not None:
                    self._apply_context(out, sample, data)
        except LLMError as e:
            out.errors.append(f"{e.kind}: {e.message}"[:200])
        except Exception as e:  # never raise per sample
            log.warning("judge failed on %s", sample.id, exc_info=True)
            out.errors.append(f"{type(e).__name__}: {e}"[:200])
        return out

    def _apply_answer(self, out: SampleScores, sample: JudgeSample, data: dict) -> None:
        claims = data["claims"]
        out.claims = claims
        out.questions = data["questions"]
        out.noncommittal = data["noncommittal"]
        if "faithfulness" in self.metrics:
            out.faithfulness = M.faithfulness([c["supported"] for c in claims])
        if "answer_relevancy" in self.metrics:
            if self.embedder is None:
                out.errors.append("answer_relevancy needs an embedder")
            elif data["questions"]:
                qv = self.embedder.embed_query(sample.question)
                gv = [self.embedder.embed_query(q) for q in data["questions"]]
                out.answer_relevancy = M.answer_relevancy(qv, gv, data["noncommittal"])

    def _apply_context(self, out: SampleScores, sample: JudgeSample, data: dict) -> None:
        out.context_verdicts = data["contexts"]
        out.reference_claims = data["reference_claims"]
        if "context_utilization" in self.metrics:
            by_ref = {c["ref"]: c["useful"] for c in data["contexts"]}
            useful = []
            for ref in sample.refs:
                if ref not in by_ref:
                    out.errors.append(f"missing verdict for {ref}")
                useful.append(by_ref.get(ref, False))
            out.context_utilization = M.context_precision(useful)
        if "context_recall" in self.metrics and sample.reference:
            out.context_recall = M.context_recall([c["attributed"] for c in data["reference_claims"]])

    @classmethod
    def from_settings(
        cls,
        s: Settings,
        *,
        metrics: Sequence[str] = METRICS,
        llm: LLM | None = None,
        embedder: Embeds | None = None,
        use_cache: bool = True,
    ) -> RagasJudge:
        if llm is None:
            from warehouse_agent.llm import GeminiLLM

            key = s.gemini_api_key.get_secret_value() if s.gemini_api_key else None
            if not key:
                raise LLMError("config", "GEMINI_API_KEY not set; the judge needs it")
            llm = GeminiLLM(
                key,
                s.eval_judge_model,
                thinking_level=s.eval_judge_thinking_level,
                compat=s.eval_judge_compat,
                max_output_tokens=s.eval_judge_max_tokens,
                timeout_seconds=s.eval_judge_timeout_seconds,
                max_retries=s.llm_max_retries,
                max_backoff_seconds=s.llm_max_backoff_seconds,
                retry_429_base_seconds=s.llm_retry_429_base_seconds,
                retry_5xx_base_seconds=s.llm_retry_5xx_base_seconds,
                retry_timeouts=s.llm_retry_timeouts,
            )
        if embedder is None and "answer_relevancy" in metrics:
            from warehouse_agent.embeddings import Embedder

            embedder = Embedder(s.embedding_model, s.embedding_batch_size)
        return cls(
            llm,
            embedder,
            cache=JudgeCache(s.eval_judge_cache_dir if use_cache else None),
            model_id=s.eval_judge_model,
            metrics=metrics,
            n_questions=s.eval_judge_questions,
            max_claims=s.eval_judge_max_claims,
            max_tokens=s.eval_judge_max_tokens,
        )


def summarize_judge(scores: Sequence[SampleScores]) -> dict:
    summary: dict = {}
    for m in METRICS:
        vals = [getattr(s, m) for s in scores if getattr(s, m) is not None]
        summary[m] = {"mean": M.mean_or_none(vals), "n": len(vals)}
    summary["samples"] = len(scores)
    summary["llm_calls"] = sum(s.llm_calls for s in scores)
    summary["cache_hits"] = sum(s.cache_hits for s in scores)
    summary["input_tokens"] = sum(s.input_tokens for s in scores)
    summary["output_tokens"] = sum(s.output_tokens for s in scores)
    summary["samples_with_errors"] = sum(1 for s in scores if s.errors)
    return summary


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.2f}"


def run_judge(
    judge: RagasJudge,
    samples: Sequence[JudgeSample],
    *,
    max_calls: int,
    delay: float = 0.0,
    tracer: Tracer | None = None,
    out=print,
    sleep=time.sleep,
) -> dict:
    budget = CallBudget(max_calls, run_id=uuid.uuid4().hex, tracer=tracer)
    scores: list[SampleScores] = []
    stopped_early = False
    for s in samples:
        need = judge.uncached_calls(s)
        if budget.remaining < need:
            out(f"Stopping early: {budget.remaining} calls left, {s.id} needs {need}.")
            stopped_early = True
            break
        sc = judge.score(s, budget)
        scores.append(sc)
        line = (
            f"{sc.id} faith={_fmt(sc.faithfulness)} rel={_fmt(sc.answer_relevancy)} "
            f"util={_fmt(sc.context_utilization)} recall={_fmt(sc.context_recall)} "
            f"calls={sc.llm_calls} cached={sc.cache_hits}"
        )
        if sc.errors:
            line += " [" + "; ".join(sc.errors) + "]"
        out(line)
        if any(e.startswith(("rate_limit:", "budget:")) for e in sc.errors):
            out("Rate limit or budget error: stopping early with partial results.")
            stopped_early = True
            break
        if delay and sc.llm_calls:
            sleep(delay)
    return {
        "scores": scores,
        "summary": summarize_judge(scores),
        "calls_used": budget.used,
        "cache_hits": sum(sc.cache_hits for sc in scores),
        "stopped_early": stopped_early,
    }
