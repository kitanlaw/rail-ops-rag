"""Wire the pieces together: corpus -> chunks -> index -> retriever -> generator."""
from __future__ import annotations

from dataclasses import dataclass

from railrag.chunking import chunk_corpus
from railrag.config import Settings
from railrag.corpus import load_corpus
from railrag.embedders import FastEmbedDense, FastEmbedReranker, FastEmbedSparse
from railrag.generator import Answer, Generator, make_generator
from railrag.index import HybridIndex
from railrag.retriever import Result, Retriever


@dataclass(frozen=True)
class RagResponse:
    answer: Answer
    results: tuple[Result, ...]


class RagPipeline:
    def __init__(self, retriever: Retriever, generator: Generator):
        self.retriever, self.generator = retriever, generator

    def ask(self, question: str, mode: str = "hybrid", rerank: bool = True, top_k: int | None = None) -> RagResponse:
        if not question.strip():
            raise ValueError("Question is empty")
        results = self.retriever.retrieve(question, mode=mode, rerank=rerank, top_k=top_k)
        return RagResponse(self.generator.generate(question, results), results)


def build_retriever(settings: Settings, rebuild: bool = False) -> Retriever:
    """Open the on-disk index, building it from the corpus if missing or if rebuild=True."""
    index = HybridIndex.on_disk(
        settings.index_path,
        FastEmbedDense(settings.dense_model),
        FastEmbedSparse(settings.sparse_model),
        collection=settings.collection,
    )
    # Chunking is cheap (no embedding), so always do it and compare with what is indexed.
    # This catches interrupted builds, corpus edits that change the chunk count, and a
    # dense model swap that changes the vector size.
    chunks = chunk_corpus(load_corpus(settings.corpus_dir), settings.chunk_chars, settings.chunk_overlap)
    if rebuild or not index.is_current(len(chunks)):
        index.build(chunks)
    return Retriever(index, FastEmbedReranker(settings.rerank_model), settings.candidates, settings.top_k)


def build_pipeline(settings: Settings, rebuild: bool = False) -> RagPipeline:
    return RagPipeline(build_retriever(settings, rebuild), make_generator(settings))
