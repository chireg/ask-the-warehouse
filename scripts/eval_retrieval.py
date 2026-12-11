"""Phase 2 retrieval evaluation: knowledge-doc labels plus a review proxy set.

    uv run python scripts/eval_retrieval.py                 # all modes
    uv run python scripts/eval_retrieval.py --show 3        # also print top-3 review hits per query
    uv run python scripts/eval_retrieval.py --modes vector,hybrid+rerank

Warm-up (model loads, BM25 build) is timed separately and excluded from latency.
The first run downloads the reranker model (about 470 MB). Review metrics are proxies
(score agreement and keyword presence), not relevance judgements.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from warehouse_agent.config import get_settings
from warehouse_agent.embeddings import pick_device
from warehouse_agent.retrieval import Filters, Retriever
from warehouse_agent.retrieval.bm25 import strip_accents

ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_FILE = ROOT / "eval" / "retrieval_knowledge.jsonl"
REVIEWS_FILE = ROOT / "eval" / "retrieval_reviews.jsonl"
K = 10

# name -> (mode, rerank)
MODES = {
    "vector": ("vector", False),
    "bm25": ("bm25", False),
    "hybrid": ("hybrid", False),
    "vector+rerank": ("vector", True),
    "hybrid+rerank": ("hybrid", True),
}


def first_relevant_rank(labels: list[str], expected: list[str]) -> int | None:
    """1-based rank of the first label that is expected, or None."""
    wanted = set(expected)
    for rank, label in enumerate(labels, start=1):
        if label in wanted:
            return rank
    return None


def mrr(ranks: list[int | None], cutoff: int = K) -> float:
    return statistics.fmean(1 / r if r is not None and r <= cutoff else 0.0 for r in ranks)


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, (time.perf_counter() - start) * 1000


def score_baselines(conn, reviews: list[dict]) -> dict[tuple[int, ...], float]:
    """Share of reviews whose score is in each expect_scores set (random-pick baseline)."""
    rows = conn.execute(
        "SELECT (metadata->>'review_score')::int, count(*) FROM documents "
        "WHERE source = 'review' GROUP BY 1"
    ).fetchall()
    counts = {int(score): int(n) for score, n in rows}
    total = sum(counts.values())
    return {
        tuple(q["expect_scores"]): sum(counts.get(s, 0) for s in q["expect_scores"]) / total
        for q in reviews
    }


def check_labels(conn, knowledge: list[dict]) -> None:
    rows = conn.execute(
        "SELECT source_id, metadata->>'section' FROM documents WHERE source = 'knowledge'"
    ).fetchall()
    existing = {f"{sid}#{section}" for sid, section in rows}
    missing = sorted({e for q in knowledge for e in q["expected"]} - existing)
    if missing:
        sys.exit("Expected labels missing from the database:\n  " + "\n  ".join(missing))


def run_mode(r: Retriever, mode: str, rerank: bool, knowledge, reviews) -> dict:
    latencies: list[float] = []
    ranks: list[int | None] = []
    for q in knowledge:
        hits, ms = timed(
            r.search, q["question"], k=K, mode=mode,
            filters=Filters(source="knowledge"), rerank=rerank,
        )
        latencies.append(ms)
        labels = [f"{h.source_id}#{h.metadata['section']}" for h in hits]
        ranks.append(first_relevant_rank(labels, q["expected"]))

    agreements: list[float] = []
    keywords: list[float] = []
    for q in reviews:
        hits, ms = timed(
            r.search, q["query"], k=K, mode=mode,
            filters=Filters(source="review"), rerank=rerank,
        )
        latencies.append(ms)
        n = max(len(hits), 1)
        agreements.append(sum(h.metadata.get("review_score") in q["expect_scores"] for h in hits) / n)
        keywords.append(
            sum(any(kw in strip_accents(h.content.lower()) for kw in q["keywords"]) for h in hits) / n
        )

    return {
        "hit1": statistics.fmean(rk == 1 for rk in ranks),
        "hit5": statistics.fmean(rk is not None and rk <= 5 for rk in ranks),
        "mrr": mrr(ranks),
        "agreement": statistics.fmean(agreements),
        "keyword": statistics.fmean(keywords),
        "median": statistics.median(latencies),
        "p95": statistics.quantiles(latencies, n=20)[18],
    }


def filter_check(r: Retriever) -> None:
    cases = [
        ("product arrived broken", Filters(category="bed_bath_table", max_score=2)),
        ("delivery was late", Filters(customer_state="RJ", date_from="2018-01-01")),
    ]
    print("\nFilter sanity check (hybrid+rerank):")
    for query, filters in cases:
        hits = r.search(query, k=K, mode="hybrid", filters=filters, rerank=True)
        bad = [h.citation() for h in hits if not filters.matches(h.source, h.metadata)]
        print(f"  {query!r} {filters}: {len(hits)} hits (expect {K}), {len(bad)} violating")
        assert not bad, f"hits violate filters: {bad}"
    print("  OK")


def show_hits(r: Retriever, reviews: list[dict], n: int) -> None:
    print(f"\nTop-{n} review hits per query (hybrid+rerank): score | review_score | content")
    for q in reviews:
        print(f"\n> {q['query']}  (expect scores {q['expect_scores']})")
        hits = r.search(q["query"], k=n, mode="hybrid", filters=Filters(source="review"), rerank=True)
        for h in hits:
            text = " ".join(h.content.split())[:120]
            print(f"  {h.score:8.3f} | {h.metadata.get('review_score')} | {text}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modes", default=",".join(MODES), help=f"comma list of: {', '.join(MODES)}")
    ap.add_argument("--show", type=int, default=0, metavar="N", help="print top-N review hits per query")
    args = ap.parse_args()

    names = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = [m for m in names if m not in MODES]
    if unknown:
        sys.exit(f"Unknown modes: {unknown}; choose from {list(MODES)}")

    knowledge = load_jsonl(KNOWLEDGE_FILE)
    reviews = load_jsonl(REVIEWS_FILE)
    s = get_settings()
    r = Retriever.from_settings()
    try:
        check_labels(r.vector.conn, knowledge)
        baselines = score_baselines(r.vector.conn, reviews)

        print("Warm-up:")
        _, ms = timed(r.search, "warm up", k=K, mode="vector", rerank=False)
        print(f"  vector (embedder load + query): {ms / 1000:.1f}s")
        _, ms = timed(r.search, "warm up", k=K, mode="bm25", rerank=False)
        built = ", ".join(f"{src} {sec:.1f}s" for src, sec in r.bm25.build_seconds.items())
        print(f"  bm25 (index build + query): {ms / 1000:.1f}s; build per source: {built}")
        _, ms = timed(r.search, "warm up", k=K, mode="vector", rerank=True)
        print(f"  rerank (model load/download + query): {ms / 1000:.1f}s")

        print("\nSettings:")
        print(f"  EMBEDDING_MODEL={s.embedding_model}  device={pick_device()}")
        print(f"  RERANKER_MODEL={r.reranker.model_name}")
        print(
            f"  candidates={r.candidates} rerank_top_n={r.rerank_top_n} rrf_k={r.rrf_k} "
            f"ef_search={s.vector_ef_search} k={K}"
        )
        print(f"  knowledge questions={len(knowledge)} review queries={len(reviews)}")

        results = {}
        for name in names:
            mode, rerank = MODES[name]
            print(f"  running {name} ...", file=sys.stderr, flush=True)
            results[name] = run_mode(r, mode, rerank, knowledge, reviews)

        print()
        print(
            "| Mode | Knowledge hit@1 | hit@5 | MRR@10 | Review score agreement@10 "
            "| Review keyword@10 | Median latency (ms) | p95 latency (ms) |"
        )
        print("|---|---|---|---|---|---|---|---|")
        for name, m in results.items():
            print(
                f"| {name} | {m['hit1']:.2f} | {m['hit5']:.2f} | {m['mrr']:.3f} "
                f"| {m['agreement']:.1%} | {m['keyword']:.1%} | {m['median']:.0f} | {m['p95']:.0f} |"
            )

        print("\nRandom baseline for score agreement (share of all reviews in expect_scores):")
        for scores, share in baselines.items():
            print(f"  {list(scores)}: {share:.1%}")

        filter_check(r)
        if args.show:
            show_hits(r, reviews, args.show)
    finally:
        r.close()


if __name__ == "__main__":
    main()
