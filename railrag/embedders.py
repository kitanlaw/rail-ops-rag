"""Embedding and re-ranking interfaces, with FastEmbed (local ONNX) implementations.

The protocols let tests swap in fakes and let you swap in Azure OpenAI,
Databricks or any other provider without touching the index code.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class SparseVector:
    indices: tuple[int, ...]
    values: tuple[float, ...]


class DenseEmbedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SparseEmbedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[SparseVector]: ...

    def embed_query(self, text: str) -> SparseVector: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class FastEmbedDense:
    """Dense sentence embeddings (default BAAI/bge-small-en-v1.5, 384 dims)."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name)
        self.dim = len(next(iter(self._model.query_embed("probe"))))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


def _to_sparse(raw) -> SparseVector:
    return SparseVector(tuple(int(i) for i in raw.indices), tuple(float(v) for v in raw.values))


class FastEmbedSparse:
    """BM25 term weights (Qdrant applies IDF at query time)."""

    def __init__(self, model_name: str):
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(model_name)

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [_to_sparse(v) for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> SparseVector:
        return _to_sparse(next(iter(self._model.query_embed(text))))


class FastEmbedReranker:
    """Cross-encoder re-ranker (default ms-marco-MiniLM-L-6-v2)."""

    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, list(texts))]
