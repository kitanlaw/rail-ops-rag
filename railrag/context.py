"""Assemble retrieved chunks into a numbered, citable context block."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from railrag.retriever import Result


@dataclass(frozen=True)
class Citation:
    number: int
    chunk_id: str
    doc_id: str
    title: str
    section: str


def _block(number: int, result: Result) -> str:
    c = result.chunk
    where = f"{c.title} > {c.section}" if c.section else c.title
    return f"[{number}] ({c.doc_id}) {where}\n{c.text}"


def build_context(results: Sequence[Result], max_chars: int) -> tuple[str, tuple[Citation, ...]]:
    """Number each source [1..n] until the character budget is used. Always keeps the first source."""
    blocks: list[str] = []
    citations: list[Citation] = []
    used = 0
    for result in results:
        number = len(blocks) + 1
        block = _block(number, result)
        if blocks and used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block) + 2
        c = result.chunk
        citations.append(Citation(number, c.chunk_id, c.doc_id, c.title, c.section))
    return "\n\n".join(blocks), tuple(citations)
