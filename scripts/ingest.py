"""Phase 1 ingestion: CSVs into DuckDB, reviews and knowledge docs into pgvector.

    uv run python scripts/ingest.py                  # everything
    uv run python scripts/ingest.py --only warehouse # rebuild DuckDB only
    uv run python scripts/ingest.py --only vectors   # embed only (needs the DuckDB file)
    uv run python scripts/ingest.py --limit 500      # quick trial: first 500 reviews

Safe to re-run: the warehouse is rebuilt from scratch, and only new or changed documents
are embedded. The first run downloads the embedding model (about 1.1 GB).
"""

import argparse
import sys
import time

import duckdb

from warehouse_agent.config import get_settings
from warehouse_agent.documents import knowledge_documents, review_documents
from warehouse_agent.embeddings import Embedder
from warehouse_agent.vectorstore import connect, ensure_schema, sync_source
from warehouse_agent.warehouse import build_warehouse


def ingest_warehouse() -> None:
    s = get_settings()
    start = time.perf_counter()
    counts = build_warehouse(s.resolve(s.raw_data_dir), s.resolve(s.duckdb_path))
    for table, n in counts.items():
        print(f"  {table:<22} {n:>10,} rows")
    print(f"Warehouse built in {time.perf_counter() - start:.1f}s: {s.resolve(s.duckdb_path)}")


def ingest_vectors(limit: int | None) -> None:
    s = get_settings()
    db_path = s.resolve(s.duckdb_path)
    if not db_path.is_file():
        sys.exit(f"{db_path} not found: run without --only vectors first")

    with duckdb.connect(str(db_path), read_only=True) as duck:
        reviews = review_documents(duck, limit=limit)
    knowledge = knowledge_documents(s.resolve(s.knowledge_dir))
    print(f"Documents: {len(reviews):,} reviews, {len(knowledge)} knowledge chunks")

    embedder = Embedder(s.embedding_model, batch_size=s.embedding_batch_size)
    print(f"Loading {s.embedding_model} ...")
    if embedder.dim != s.embedding_dim:
        sys.exit(
            f"{s.embedding_model} produces {embedder.dim}-dim vectors but EMBEDDING_DIM is "
            f"{s.embedding_dim}; set EMBEDDING_DIM={embedder.dim} in .env"
        )
    print(f"  device: {embedder.model.device}")

    def progress(done: int, total: int) -> None:
        print(f"\r  embedded {done:,}/{total:,}", end="", flush=True)

    with connect(s.pg_dsn) as conn:
        ensure_schema(conn, s.embedding_dim)
        for source, docs, prune in (
            ("knowledge", knowledge, True),
            ("review", reviews, limit is None),  # a --limit run must not delete the rest
        ):
            start = time.perf_counter()
            result = sync_source(conn, source, docs, embedder.embed_passages, on_progress=progress)
            if result.embedded:
                print()
            print(
                f"  {source}: {result.total:,} docs, {result.embedded:,} embedded, "
                f"{result.unchanged:,} unchanged, {result.deleted:,} deleted "
                f"({time.perf_counter() - start:.1f}s)"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["warehouse", "vectors"])
    parser.add_argument("--limit", type=int, help="embed only the first N reviews (trial run)")
    args = parser.parse_args()

    if args.only != "vectors":
        ingest_warehouse()
    if args.only != "warehouse":
        ingest_vectors(args.limit)


if __name__ == "__main__":
    main()
