"""Load markdown documents with simple `key: value` frontmatter."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

_FENCE = "---"
_CORE_KEYS = frozenset({"doc_id", "title", "doc_type"})


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    doc_type: str
    text: str
    metadata: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))


def _split_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    lines = raw.strip().splitlines()
    if not lines or lines[0].strip() != _FENCE:
        return {}, raw.strip()
    try:
        end = next(i for i, line in enumerate(lines[1:], 1) if line.strip() == _FENCE)
    except StopIteration as exc:
        raise ValueError("Frontmatter opened with '---' but never closed") from exc
    meta = {}
    for line in lines[1:end]:
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip()
    return meta, "\n".join(lines[end + 1 :]).strip()


def _first_heading(body: str) -> str | None:
    for line in body.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return None


def parse_document(raw: str, fallback_id: str) -> Document:
    meta, body = _split_frontmatter(raw)
    if not body:
        raise ValueError(f"Document '{meta.get('doc_id', fallback_id)}' has no body text")
    doc_id = meta.get("doc_id") or fallback_id
    title = meta.get("title") or _first_heading(body) or doc_id
    extra = {k: v for k, v in meta.items() if k not in _CORE_KEYS}
    return Document(
        doc_id=doc_id,
        title=title,
        doc_type=meta.get("doc_type", "unknown"),
        text=body,
        metadata=MappingProxyType(extra),
    )


def load_corpus(directory: Path | str) -> tuple[Document, ...]:
    """Read every *.md file in `directory`, sorted by doc_id."""
    path = Path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {path}")
    docs = [parse_document(f.read_text(encoding="utf-8"), f.stem) for f in sorted(path.glob("*.md"))]
    if not docs:
        raise ValueError(f"No markdown documents in {path}")
    ids = [d.doc_id for d in docs]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"Duplicate doc_id values: {', '.join(dupes)}")
    return tuple(sorted(docs, key=lambda d: d.doc_id))
