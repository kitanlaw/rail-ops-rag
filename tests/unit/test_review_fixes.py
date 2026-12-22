"""Regression tests for issues found in code review."""
import json

import pytest

from railrag.chunking import chunk_document, split_sections, window
from railrag.corpus import Document
from railrag.eval.answer_eval import AnswerScore, format_answer_report
from railrag.eval.dataset import check_against_corpus, load_cases
from railrag.eval.metrics import reciprocal_rank
from railrag.generator import ClaudeGenerator, ExtractiveGenerator
from railrag.index import HybridIndex
from railrag.pipeline import RagPipeline
from tests.conftest import FakeDense, FakeSparse


def test_oversize_sentence_is_split_not_truncated():
    text = "X" * 500 + ". Short tail sentence."
    pieces = window(text, max_chars=200, overlap=50)
    assert sum(p.count("X") for p in pieces) >= 500
    assert all(len(p) <= 200 for p in pieces)


def test_windows_respect_budget_including_overlap():
    text = " ".join(f"Sentence {i} has a few words in it." for i in range(80))
    pieces = window(text, max_chars=200, overlap=80)
    assert all(len(p) <= 200 for p in pieces)


def test_only_leading_title_heading_is_dropped():
    body = "# Title\n\n## A\nalpha\n\n# Other\nbeta\n\n```\n## not heading\n```\n"
    sections = split_sections(body)
    assert [s for s, _ in sections] == ["A", "Other"]
    assert "## not heading" in sections[1][1]


def test_mrr_respects_cutoff():
    assert reciprocal_rank(["x", "y", "a"], {"a"}, k=2) == 0.0
    assert reciprocal_rank(["x", "y", "a"], {"a"}, k=3) == pytest.approx(1 / 3)


def test_dataset_rejects_string_relevant_and_duplicate_qids(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"qid": "q1", "question": "?", "relevant": "wo-1", "kind": "k"}) + "\n")
    with pytest.raises(ValueError, match="relevant"):
        load_cases(bad)
    row = json.dumps({"qid": "q1", "question": "?", "relevant": [], "kind": "k"})
    dup = tmp_path / "dup.jsonl"
    dup.write_text(row + "\n" + row + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_cases(dup)


def test_check_against_corpus_flags_unknown_ids(tmp_path, corpus):
    f = tmp_path / "q.jsonl"
    f.write_text(json.dumps({"qid": "q1", "question": "?", "relevant": ["nope"], "kind": "k"}) + "\n")
    with pytest.raises(ValueError, match="nope"):
        check_against_corpus(load_cases(f), {d.doc_id for d in corpus})


def test_pipeline_ask_honours_top_k(retriever):
    response = RagPipeline(retriever, ExtractiveGenerator()).ask("hot box detector", top_k=2)
    assert len(response.results) == 2


def test_index_is_current_detects_partial_build(chunks):
    idx = HybridIndex.in_memory(FakeDense(), FakeSparse(), collection="partial")
    assert not idx.is_current(len(chunks))
    idx.build(chunks[:5])
    assert idx.is_current(5)
    assert not idx.is_current(len(chunks))


def test_answer_report_shows_na_for_empty_buckets():
    report = format_answer_report(AnswerScore("claude", 1.0, None, 1.0, 1.0))
    assert "n/a" in report


def test_extractive_report_warns():
    report = format_answer_report(AnswerScore("extractive", 1.0, 0.0, 1.0, 1.0))
    assert "extractive" in report.lower() and "not meaningful" in report.lower()


class _Msgs:
    def __init__(self, text):
        self.text, self.calls = text, []

    def create(self, **kw):
        self.calls.append(kw)
        from types import SimpleNamespace
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.text)], stop_reason="end_turn")


def test_claude_prompt_delimits_sources_and_empty_text_abstains(retriever):
    from types import SimpleNamespace
    results = retriever.retrieve("TM-217")
    msgs = _Msgs("")
    answer = ClaudeGenerator(SimpleNamespace(messages=msgs), model="m").generate("q", results)
    assert "<sources>" in msgs.calls[0]["messages"][0]["content"]
    assert answer.abstained
