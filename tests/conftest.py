"""Shared fixtures. Fake embedders keep unit tests fast, deterministic and offline."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import pytest

from railrag.chunking import chunk_corpus
from railrag.corpus import load_corpus
from railrag.embedders import SparseVector
from railrag.index import HybridIndex
from railrag.retriever import Retriever

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data" / "corpus"
EVAL_PATH = ROOT / "data" / "eval" / "questions.jsonl"

_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _bucket(token: str, size: int) -> int:
    return int(hashlib.md5(token.encode()).hexdigest(), 16) % size


class FakeDense:
    """Hashed bag-of-words vectors, L2-normalised."""

    dim = 64

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokens(text):
            vec[_bucket(tok, self.dim)] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeSparse:
    """Exact-token term counts, like a tiny BM25 without IDF."""

    def _sparse(self, text: str) -> SparseVector:
        counts: dict[int, float] = {}
        for tok in tokens(text):
            idx = _bucket(tok, 100_000)
            counts[idx] = counts.get(idx, 0.0) + 1.0
        items = sorted(counts.items())
        return SparseVector(tuple(i for i, _ in items), tuple(v for _, v in items))

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self._sparse(t) for t in texts]

    def embed_query(self, text: str) -> SparseVector:
        return self._sparse(text)


class FakeReranker:
    """Scores by query-token overlap."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(tokens(query))
        return [float(len(q & set(tokens(t)))) for t in texts]


@pytest.fixture(scope="session")
def corpus():
    return load_corpus(CORPUS_DIR)


@pytest.fixture(scope="session")
def chunks(corpus):
    return chunk_corpus(corpus, max_chars=700, overlap=120)


@pytest.fixture(scope="session")
def index(chunks):
    idx = HybridIndex.in_memory(FakeDense(), FakeSparse(), collection="test")
    idx.build(chunks)
    return idx


@pytest.fixture()
def retriever(index):
    return Retriever(index, reranker=FakeReranker(), candidates=20, top_k=5)
