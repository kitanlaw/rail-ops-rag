import pytest

from railrag.chunking import chunk_corpus, chunk_document
from railrag.corpus import Document, load_corpus, parse_document

RAW = """---
doc_id: wo-1
title: Work Order 1
doc_type: work_order
asset: PLR 1
---
# Work Order 1

## Problem
Engine overheated.

## Fix
Replaced blower.
"""


def test_parse_document_reads_frontmatter_and_body():
    doc = parse_document(RAW, fallback_id="ignored")
    assert doc.doc_id == "wo-1"
    assert doc.title == "Work Order 1"
    assert doc.doc_type == "work_order"
    assert doc.metadata["asset"] == "PLR 1"
    assert doc.text.startswith("# Work Order 1")


def test_parse_document_without_frontmatter_uses_fallbacks():
    doc = parse_document("# Heading here\n\nBody text.", fallback_id="plain")
    assert doc.doc_id == "plain"
    assert doc.title == "Heading here"
    assert doc.doc_type == "unknown"


def test_parse_document_rejects_empty_body():
    with pytest.raises(ValueError):
        parse_document("---\ndoc_id: x\n---\n   \n", fallback_id="x")


def test_load_corpus_reads_all_files_sorted(corpus):
    assert len(corpus) == 24
    ids = [d.doc_id for d in corpus]
    assert ids == sorted(ids)
    assert len(set(ids)) == len(ids)


def test_load_corpus_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "missing")
    with pytest.raises(ValueError):
        load_corpus(tmp_path)


def test_load_corpus_rejects_duplicate_ids(tmp_path):
    (tmp_path / "a.md").write_text(RAW)
    (tmp_path / "b.md").write_text(RAW)
    with pytest.raises(ValueError, match="Duplicate"):
        load_corpus(tmp_path)


def test_chunk_document_splits_on_sections_and_keeps_headers():
    doc = parse_document(RAW, fallback_id="x")
    chunks = chunk_document(doc, max_chars=700, overlap=100)
    sections = [c.section for c in chunks]
    assert sections == ["Problem", "Fix"]
    assert chunks[0].chunk_id == "wo-1#0"
    assert "Work Order 1" in chunks[0].embed_text
    assert "Problem" in chunks[0].embed_text
    assert chunks[1].position == 1


def test_long_section_is_windowed_with_overlap():
    body = " ".join(f"Sentence number {i} about traction motors." for i in range(60))
    doc = Document("long", "Long doc", "procedure", f"## Body\n{body}", {})
    chunks = chunk_document(doc, max_chars=300, overlap=80)
    assert len(chunks) > 3
    assert all(len(c.text) <= 300 for c in chunks)
    # consecutive windows share text (overlap)
    tail = chunks[0].text[-40:]
    assert chunks[1].text.find(tail.split(". ")[-1][:15]) != -1


def test_chunk_document_validates_arguments():
    doc = parse_document(RAW, fallback_id="x")
    with pytest.raises(ValueError):
        chunk_document(doc, max_chars=100, overlap=100)


def test_chunk_corpus_covers_every_document(corpus, chunks):
    assert {c.doc_id for c in chunks} == {d.doc_id for d in corpus}
    assert len({c.chunk_id for c in chunks}) == len(chunks)
