"""Two-stage retrieval: wide candidate search, then cross-encoder re-ranking."""
from __future__ import annotations

from dataclasses import dataclass

from railrag.chunking import Chunk
from railrag.embedders import Reranker
from railrag.index import HybridIndex


@dataclass(frozen=True)
class Result:
    chunk: Chunk
    score: float
    rerank_score: float | None = None


class Retriever:
    def __init__(self, index: HybridIndex, reranker: Reranker | None = None, candidates: int = 20, top_k: int = 5):
        self.index, self.reranker, self.candidates, self.top_k = index, reranker, candidates, top_k

    def retrieve(self, query: str, mode: str = "hybrid", rerank: bool = True, top_k: int | None = None) -> tuple[Result, ...]:
        k = self.top_k if top_k is None else top_k
        if k < 1:
            raise ValueError("top_k must be at least 1")
        hits = self.index.search(query, mode=mode, limit=max(self.candidates, k))
        results = tuple(Result(h.chunk, h.score) for h in hits)
        if rerank and self.reranker is not None and results:
            results = self._rerank(query, results)
        return results[:k]

    def _rerank(self, query: str, results: tuple[Result, ...]) -> tuple[Result, ...]:
        scores = self.reranker.score(query, [r.chunk.embed_text for r in results])
        rescored = (Result(r.chunk, r.score, s) for r, s in zip(results, scores))
        return tuple(sorted(rescored, key=lambda r: r.rerank_score, reverse=True))
