"""Postgres + pgvector storage for document embeddings.

One table holds every source. A row is keyed by (source, source_id, chunk_index) and
stores a hash of its text, so re-running ingestion only embeds documents that are new or
changed, and deletes rows whose document is gone.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from warehouse_agent.documents import Document

DEFAULT_TABLE = "documents"


def _ident(name: str) -> str:
    if not name.replace("_", "").isalnum():
        raise ValueError(f"invalid table name: {name!r}")
    return name


def connect(dsn: str, autocommit: bool = False) -> psycopg.Connection:
    conn = psycopg.connect(dsn, autocommit=autocommit)
    register_vector(conn)
    return conn


def ensure_schema(conn: psycopg.Connection, dim: int, table: str = DEFAULT_TABLE) -> None:
    """Create the table and its indexes. Fails clearly if the table has another dimension."""
    t = _ident(table)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    existing = conn.execute(
        """
        SELECT format_type(a.atttypid, a.atttypmod)
        FROM pg_attribute a
        WHERE a.attrelid = to_regclass(%s::text) AND a.attname = 'embedding'
        """,
        (t,),
    ).fetchone()
    if existing and existing[0] != f"vector({dim})":
        raise RuntimeError(
            f"table {t} has embedding {existing[0]}, but the model produces vector({dim}). "
            f"The embedding model changed: drop the table (DROP TABLE {t}) and re-run ingestion."
        )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {t} (
            id            bigserial PRIMARY KEY,
            source        text NOT NULL,
            source_id     text NOT NULL,
            chunk_index   integer NOT NULL,
            content       text NOT NULL,
            content_hash  text NOT NULL,
            metadata      jsonb NOT NULL DEFAULT '{{}}',
            embedding     vector({dim}) NOT NULL,
            updated_at    timestamptz NOT NULL DEFAULT now(),
            UNIQUE (source, source_id, chunk_index)
        )
        """
    )
    # HNSW with cosine distance; the vectors are normalised, so cosine matches the model.
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS {t}_embedding_hnsw "
        f"ON {t} USING hnsw (embedding vector_cosine_ops)"
    )
    conn.execute(f"CREATE INDEX IF NOT EXISTS {t}_source ON {t} (source)")
    conn.execute(f"CREATE INDEX IF NOT EXISTS {t}_metadata ON {t} USING gin (metadata)")
    conn.commit()


@dataclass
class SyncResult:
    source: str
    total: int
    embedded: int
    unchanged: int
    deleted: int


EmbedFn = Callable[[Sequence[str]], np.ndarray]


def sync_source(
    conn: psycopg.Connection,
    source: str,
    docs: Sequence[Document],
    embed: EmbedFn,
    table: str = DEFAULT_TABLE,
    batch_size: int = 512,
    prune: bool = True,
    on_progress: Callable[[int, int], None] | None = None,
) -> SyncResult:
    """Make the table's rows for `source` match `docs`.

    Embeds only documents whose text changed or that are missing. With prune=True, rows
    of this source that are not in `docs` are deleted; pass prune=False for a partial run
    (such as a --limit test run) so the rest of the source is kept.
    """
    t = _ident(table)
    if any(d.source != source for d in docs):
        raise ValueError(f"every document must have source={source!r}")

    stored = {
        (sid, idx): h
        for sid, idx, h in conn.execute(
            f"SELECT source_id, chunk_index, content_hash FROM {t} WHERE source = %s", (source,)
        ).fetchall()
    }
    wanted = {(d.source_id, d.chunk_index) for d in docs}
    todo = [d for d in docs if stored.get((d.source_id, d.chunk_index)) != d.content_hash]

    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        vectors = embed([d.content for d in batch])
        with conn.cursor() as cur:
            cur.executemany(
                f"""
                INSERT INTO {t}
                    (source, source_id, chunk_index, content, content_hash, metadata, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (source, source_id, chunk_index) DO UPDATE SET
                    content = EXCLUDED.content,
                    content_hash = EXCLUDED.content_hash,
                    metadata = EXCLUDED.metadata,
                    embedding = EXCLUDED.embedding,
                    updated_at = now()
                """,
                [
                    (d.source, d.source_id, d.chunk_index, d.content, d.content_hash,
                     Jsonb(d.metadata), np.asarray(v, dtype=np.float32))
                    for d, v in zip(batch, vectors, strict=True)
                ],
            )
        conn.commit()  # commit per batch: an interrupted run keeps what it embedded
        if on_progress:
            on_progress(min(start + batch_size, len(todo)), len(todo))

    deleted = 0
    if prune:
        stale = [key for key in stored if key not in wanted]
        with conn.cursor() as cur:
            for sid, idx in stale:
                cur.execute(
                    f"DELETE FROM {t} WHERE source = %s AND source_id = %s AND chunk_index = %s",
                    (source, sid, idx),
                )
        conn.commit()
        deleted = len(stale)

    return SyncResult(
        source=source,
        total=len(docs),
        embedded=len(todo),
        unchanged=len(docs) - len(todo),
        deleted=deleted,
    )
