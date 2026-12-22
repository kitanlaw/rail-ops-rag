import json

import pytest

from railrag.eval.dataset import load_cases
from railrag.eval.metrics import hit_at_k, recall_at_k, reciprocal_rank, unique_in_order
from railrag.eval.runner import CONFIGS, evaluate, format_report
from tests.conftest import EVAL_PATH


def test_unique_in_order():
    assert unique_in_order(["a", "b", "a", "c", "b"]) == ("a", "b", "c")


def test_recall_at_k():
    assert recall_at_k(["a", "x", "b"], {"a", "b"}, k=2) == 0.5
    assert recall_at_k(["a", "x", "b"], {"a", "b"}, k=3) == 1.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), k=1)


def test_reciprocal_rank_and_hit():
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x"], {"a"}) == 0.0
    assert hit_at_k(["a", "x"], {"a"}, k=1) == 1.0
    assert hit_at_k(["x", "a"], {"a"}, k=1) == 0.0


def test_load_cases(corpus):
    cases = load_cases(EVAL_PATH)
    assert len(cases) == 24
    known = {d.doc_id for d in corpus}
    for case in cases:
        assert case.relevant <= known
    assert sum(1 for c in cases if not c.answerable) == 2


def test_load_cases_validates(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"qid": "q1"}) + "\n")
    with pytest.raises(ValueError, match="line 1"):
        load_cases(bad)


def test_evaluate_scores_every_config(retriever):
    cases = load_cases(EVAL_PATH)
    scores = evaluate(retriever, cases, k=5)
    assert [s.name for s in scores] == [c.name for c in CONFIGS]
    for s in scores:
        assert s.questions == 22  # unanswerable questions are skipped
        assert 0.0 <= s.recall <= 1.0 and 0.0 <= s.mrr <= 1.0
        assert set(s.by_kind) >= {"keyword", "paraphrase"}


def test_format_report_is_markdown_table(retriever):
    scores = evaluate(retriever, load_cases(EVAL_PATH), k=5)
    report = format_report(scores, k=5)
    assert report.startswith("| Config |")
    assert "hybrid + rerank" in report
