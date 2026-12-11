-- Runs once, the first time the vectordb container starts with an empty volume.
-- pgvector adds the `vector` column type, distance operators (<=> cosine, <-> L2,
-- <#> inner product) and the HNSW / IVFFlat index types.
CREATE EXTENSION IF NOT EXISTS vector;
