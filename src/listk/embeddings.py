"""Query-document similarity from sentence embeddings, for choosing pivots (Section 3.2)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

__all__ = ["DEFAULT_EMBEDDING_MODEL", "embedding_similarity"]

#: The embedding model of the paper's experiments (Section 5.1.5).
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@cache
def _encoder(model: str):
    """Load a sentence-transformers model once per process."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model)


def embedding_similarity(
    documents: Sequence[str], query: str, model: str = DEFAULT_EMBEDDING_MODEL
) -> list[float]:
    """Cosine similarity of each document's embedding to the query's.

    Requires ``sentence-transformers`` (``pip install listk[embeddings]``).
    """
    encoder = _encoder(model)
    doc_vectors = encoder.encode(list(documents), normalize_embeddings=True)
    query_vector = encoder.encode([query], normalize_embeddings=True)[0]
    return (doc_vectors @ query_vector).tolist()
