"""End-to-end retrieval with the real embedding, BM25 and re-ranking models."""
import pytest

from railrag.config import Settings
from railrag.eval.dataset import load_cases
from railrag.eval.runner import evaluate
from railrag.pipeline import build_retriever
from tests.conftest import EVAL_PATH

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def real_retriever(tmp_path_factory):
    settings = Settings(index_path=str(tmp_path_factory.mktemp("qdrant")))
    retriever = build_retriever(settings, rebuild=True)
    yield retriever
    retriever.index.close()


def test_hybrid_rerank_meets_quality_bar(real_retriever):
    scores = {s.name: s for s in evaluate(real_retriever, load_cases(EVAL_PATH), k=5)}
    best = scores["hybrid + rerank"]
    assert best.recall >= 0.85
    assert best.mrr >= 0.8
    assert best.recall >= scores["dense"].recall


def test_exact_fault_code_lookup(real_retriever):
    top = real_retriever.retrieve("What does fault code TM-217 mean?")[0]
    assert top.chunk.doc_id in {"man-traction-motor-blower", "wo-2024-0412"}
