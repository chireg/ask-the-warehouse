"""Retrieval over the pgvector documents table: vector, BM25, hybrid and reranking."""

from warehouse_agent.retrieval.fusion import rrf
from warehouse_agent.retrieval.types import Filters, Hit, Mode

__all__ = ["Filters", "Hit", "Mode", "Retriever", "rrf"]


def __getattr__(name):
    # Lazy, so importing the types does not pull in the searchers (and their heavy
    # dependencies) until a Retriever is actually wanted.
    if name == "Retriever":
        from warehouse_agent.retrieval.retriever import Retriever

        return Retriever
    raise AttributeError(name)
