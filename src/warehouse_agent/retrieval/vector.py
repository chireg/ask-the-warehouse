"""Vector search over the pgvector table, with the filters applied in SQL."""

from collections.abc import Callable

import numpy as np
import psycopg

from warehouse_agent.retrieval.types import Filters, Hit
from warehouse_agent.vectorstore import DEFAULT_TABLE, _ident


class VectorSearcher:
    """Cosine nearest-neighbour search.

    Needs a connection opened with autocommit=True, so `conn.transaction()` is a real
    BEGIN/COMMIT and the per-query settings below are scoped to it.
    """

    def __init__(
        self,
        conn: psycopg.Connection,
        embed_query: Callable[[str], np.ndarray],
        table: str = DEFAULT_TABLE,
        ef_search: int = 100,
    ):
        self.conn = conn
        self.embed_query = embed_query
        self.table = _ident(table)
        self.ef_search = ef_search

    def search(self, query: str, filters: Filters, limit: int) -> list[Hit]:
        qvec = np.asarray(self.embed_query(query), dtype=np.float32)
        where, where_params = filters.to_sql()
        sql = (
            "SELECT id, source, source_id, chunk_index, content, metadata, "
            "embedding <=> %s AS distance FROM {table} WHERE {where} "
            "ORDER BY embedding <=> %s LIMIT %s"
        ).format(table=self.table, where=where)
        with self.conn.transaction():
            # SET LOCAL takes no bind parameters, hence set_config(..., is_local=true).
            self.conn.execute(
                "SELECT set_config('hnsw.ef_search', %s, true)",
                (str(max(self.ef_search, limit)),),
            )
            # Iterative scan keeps scanning when the filter drops HNSW candidates,
            # so a filtered query still fills `limit`.
            self.conn.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
            rows = self.conn.execute(sql, [qvec, *where_params, qvec, limit]).fetchall()
        # relaxed_order can return rows slightly out of order.
        rows.sort(key=lambda r: r[6])
        return [
            Hit(
                id=r[0],
                source=r[1],
                source_id=r[2],
                chunk_index=r[3],
                content=r[4],
                metadata=r[5],
                score=1 - float(r[6]),
                vector_rank=rank,
                vector_score=1 - float(r[6]),
            )
            for rank, r in enumerate(rows, start=1)
        ]
