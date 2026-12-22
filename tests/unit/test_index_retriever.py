import pytest

from railrag.index import HybridIndex
from tests.conftest import FakeDense, FakeSparse


def _doc_ids(hits):
    return [h.chunk.doc_id for h in hits]


def test_index_counts_points(index, chunks):
    assert index.count() == len(chunks)


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_search_modes_return_ranked_hits(index, mode):
    hits = index.search("TM-217 traction motor over-temperature", mode=mode, limit=5)
    assert 0 < len(hits) <= 5
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_sparse_finds_exact_fault_code(index):
    hits = index.search("AB-022", mode="sparse", limit=3)
    assert {"wo-2024-0802", "man-air-brake"} & set(_doc_ids(hits))


def test_search_rejects_unknown_mode(index):
    with pytest.raises(ValueError):
        index.search("x", mode="bogus", limit=3)


def test_search_on_empty_query_returns_nothing(index):
    assert index.search("   ", mode="hybrid", limit=3) == ()


def test_build_requires_chunks():
    idx = HybridIndex.in_memory(FakeDense(), FakeSparse(), collection="empty")
    with pytest.raises(ValueError):
        idx.build(())


def test_on_disk_index_persists(tmp_path, chunks):
    path = tmp_path / "qdrant"
    idx = HybridIndex.on_disk(path, FakeDense(), FakeSparse(), collection="disk")
    idx.build(chunks[:10])
    assert idx.exists()
    idx.close()
    reopened = HybridIndex.on_disk(path, FakeDense(), FakeSparse(), collection="disk")
    assert reopened.exists()
    assert reopened.count() == 10
    reopened.close()


def test_retriever_reranks_and_truncates(retriever):
    results = retriever.retrieve("What does fault code TM-217 mean?")
    assert len(results) == 5
    assert all(r.rerank_score is not None for r in results)
    rerank_scores = [r.rerank_score for r in results]
    assert rerank_scores == sorted(rerank_scores, reverse=True)


def test_retriever_without_rerank_keeps_index_order(retriever):
    results = retriever.retrieve("hot box detector", rerank=False, top_k=3)
    assert len(results) == 3
    assert all(r.rerank_score is None for r in results)


def test_retriever_top_k_must_be_positive(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("x", top_k=0)
