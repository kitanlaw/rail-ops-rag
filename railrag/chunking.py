"""Section-aware chunking with a sentence-packing window for long sections.

Each chunk keeps its document title and section heading, and `embed_text`
prepends both so a short chunk like "Replaced blower." still carries context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping

from railrag.corpus import Document

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    position: int
    doc_type: str
    metadata: Mapping[str, str]

    @property
    def embed_text(self) -> str:
        header = f"{self.title} | {self.section}" if self.section else self.title
        return f"{header}\n{self.text}"


def split_sections(body: str) -> list[tuple[str, str]]:
    """Return (heading, text) pairs.

    The first '# ' heading duplicates the document title and is dropped; any later
    heading starts a section. Lines inside ``` fences are never treated as headings.
    """
    sections: list[tuple[str, list[str]]] = [("", [])]
    in_fence = False
    seen_title = False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match and len(match.group(1)) == 1 and not seen_title:
            seen_title = True
            continue
        if match:
            sections.append((match.group(2).strip(), []))
        else:
            sections[-1][1].append(line)
    pairs = [(head, "\n".join(lines).strip()) for head, lines in sections]
    return [(head, text) for head, text in pairs if text]


def window(text: str, max_chars: int, overlap: int) -> list[str]:
    """Pack whole sentences into windows of at most max_chars, repeating ~overlap chars."""
    if len(text) <= max_chars:
        return [text]
    windows: list[str] = []
    current: list[str] = []
    for sentence in _pieces(text, max_chars):
        if current and _joined_len(current + [sentence]) > max_chars:
            windows.append(" ".join(current))
            current = _tail(current, overlap)
            if _joined_len(current + [sentence]) > max_chars:
                current = []
        current = current + [sentence]
    if current:
        windows.append(" ".join(current))
    return windows


def _joined_len(parts: list[str]) -> int:
    return sum(len(p) for p in parts) + max(len(parts) - 1, 0)


def _pieces(text: str, max_chars: int) -> list[str]:
    """Sentences, with any sentence longer than max_chars hard-split so no text is lost."""
    sentences = [s for s in _SENTENCE_END.split(text) if s]
    return [s[i : i + max_chars] for s in sentences for i in range(0, len(s), max_chars)]


def _tail(sentences: list[str], overlap: int) -> list[str]:
    kept: list[str] = []
    for sentence in reversed(sentences):
        if sum(len(s) + 1 for s in kept) + len(sentence) > overlap:
            break
        kept.insert(0, sentence)
    return kept


def chunk_document(doc: Document, max_chars: int = 700, overlap: int = 120) -> tuple[Chunk, ...]:
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")
    pieces = [
        (section, piece)
        for section, text in split_sections(doc.text)
        for piece in window(text, max_chars, overlap)
    ]
    return tuple(
        Chunk(
            chunk_id=f"{doc.doc_id}#{i}",
            doc_id=doc.doc_id,
            title=doc.title,
            section=section,
            text=piece,
            position=i,
            doc_type=doc.doc_type,
            metadata=doc.metadata,
        )
        for i, (section, piece) in enumerate(pieces)
    )


def chunk_corpus(docs: Iterable[Document], max_chars: int = 700, overlap: int = 120) -> tuple[Chunk, ...]:
    return tuple(c for doc in docs for c in chunk_document(doc, max_chars, overlap))
