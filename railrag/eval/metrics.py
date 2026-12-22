"""Document-level retrieval metrics. Chunks are collapsed to documents, keeping rank order."""
from __future__ import annotations

from typing import Iterable, Sequence


def unique_in_order(items: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    return tuple(x for x in items if not (x in seen or seen.add(x)))


def recall_at_k(ranked: Sequence[str], relevant: set[str] | frozenset[str], k: int) -> float:
    """Share of relevant documents found in the top k."""
    if not relevant:
        raise ValueError("recall is undefined with no relevant documents")
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: set[str] | frozenset[str], k: int | None = None) -> float:
    """1 / rank of the first relevant document within the top k (all if k is None), else 0."""
    for rank, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def hit_at_k(ranked: Sequence[str], relevant: set[str] | frozenset[str], k: int) -> float:
    return 1.0 if set(ranked[:k]) & set(relevant) else 0.0
