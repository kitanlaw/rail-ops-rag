"""Qdrant-backed index with dense, sparse (BM25) and hybrid (RRF fusion) search."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Sequence

from qdrant_client import QdrantClient, models

from railrag.chunking import Chunk
from railrag.embedders import DenseEmbedder, SparseEmbedder, SparseVector

SearchMode = Literal["dense", "sparse", "hybrid"]
MODES: tuple[str, ...] = ("dense", "sparse", "hybrid")
DENSE, SPARSE = "dense", "bm25"
_BATCH = 64


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _qdrant_sparse(vec: SparseVector) -> models.SparseVector:
    return models.SparseVector(indices=list(vec.indices), values=list(vec.values))


def _payload(chunk: Chunk) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "title": chunk.title,
        "section": chunk.section,
        "text": chunk.text,
        "position": chunk.position,
        "doc_type": chunk.doc_type,
        "metadata": dict(chunk.metadata),
    }


def _chunk_from_payload(p: dict) -> Chunk:
    return Chunk(
        chunk_id=p["chunk_id"],
        doc_id=p["doc_id"],
        title=p["title"],
        section=p["section"],
        text=p["text"],
        position=p["position"],
        doc_type=p["doc_type"],
        metadata=MappingProxyType(p.get("metadata", {})),
    )


class HybridIndex:
    def __init__(self, client: QdrantClient, collection: str, dense: DenseEmbedder, sparse: SparseEmbedder):
        self.client, self.collection, self.dense, self.sparse = client, collection, dense, sparse

    @classmethod
    def in_memory(cls, dense: DenseEmbedder, sparse: SparseEmbedder, collection: str = "rail_ops") -> "HybridIndex":
        return cls(QdrantClient(":memory:"), collection, dense, sparse)

    @classmethod
    def on_disk(cls, path: Path | str, dense: DenseEmbedder, sparse: SparseEmbedder, collection: str = "rail_ops") -> "HybridIndex":
        return cls(QdrantClient(path=str(path)), collection, dense, sparse)

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def is_current(self, expected_chunks: int) -> bool:
        """True when the collection exists, holds every expected chunk, and matches the dense model's size."""
        if not self.exists():
            return False
        info = self.client.get_collection(self.collection)
        dense_size = info.config.params.vectors[DENSE].size
        return dense_size == self.dense.dim and self.count() == expected_chunks

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def close(self) -> None:
        self.client.close()

    def build(self, chunks: Sequence[Chunk]) -> int:
        """(Re)create the collection and index every chunk. Returns the number indexed."""
        if not chunks:
            raise ValueError("Cannot build an index from zero chunks")
        if self.exists():
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: models.VectorParams(size=self.dense.dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for start in range(0, len(chunks), _BATCH):
            self._upsert(chunks[start : start + _BATCH])
        return len(chunks)

    def _upsert(self, batch: Sequence[Chunk]) -> None:
        texts = [c.embed_text for c in batch]
        dense_vecs = self.dense.embed_documents(texts)
        sparse_vecs = self.sparse.embed_documents(texts)
        points = [
            models.PointStruct(
                id=_point_id(c.chunk_id),
                vector={DENSE: d, SPARSE: _qdrant_sparse(s)},
                payload=_payload(c),
            )
            for c, d, s in zip(batch, dense_vecs, sparse_vecs)
        ]
        self.client.upsert(self.collection, points=points)

    def search(self, query: str, mode: str = "hybrid", limit: int = 20) -> tuple[Hit, ...]:
        if mode not in MODES:
            raise ValueError(f"Unknown search mode '{mode}'. Use one of {MODES}.")
        if not query.strip():
            return ()
        if mode == "dense":
            response = self.client.query_points(self.collection, query=self.dense.embed_query(query), using=DENSE, limit=limit)
        elif mode == "sparse":
            response = self.client.query_points(
                self.collection, query=_qdrant_sparse(self.sparse.embed_query(query)), using=SPARSE, limit=limit
            )
        else:
            response = self._hybrid(query, limit)
        return tuple(Hit(_chunk_from_payload(p.payload), float(p.score)) for p in response.points)

    def _hybrid(self, query: str, limit: int):
        prefetch = [
            models.Prefetch(query=self.dense.embed_query(query), using=DENSE, limit=limit),
            models.Prefetch(query=_qdrant_sparse(self.sparse.embed_query(query)), using=SPARSE, limit=limit),
        ]
        return self.client.query_points(
            self.collection, prefetch=prefetch, query=models.FusionQuery(fusion=models.Fusion.RRF), limit=limit
        )
