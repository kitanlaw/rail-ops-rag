"""Runtime settings. Defaults are sensible; environment variables override them."""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    corpus_dir: str = str(PROJECT_ROOT / "data" / "corpus")
    eval_path: str = str(PROJECT_ROOT / "data" / "eval" / "questions.jsonl")
    index_path: str = str(PROJECT_ROOT / ".qdrant")
    collection: str = "rail_ops"
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    llm_model: str = "claude-haiku-5-5"
    chunk_chars: int = 700
    chunk_overlap: int = 120
    candidates: int = 20
    top_k: int = 5
    max_context_chars: int = 6000


_ENV_OVERRIDES = {
    "RAILRAG_INDEX_PATH": "index_path",
    "RAILRAG_CORPUS_DIR": "corpus_dir",
    "RAILRAG_LLM_MODEL": "llm_model",
}


def load_settings(env: dict[str, str] | None = None) -> Settings:
    """Build settings, applying any RAILRAG_* environment overrides."""
    source = os.environ if env is None else env
    overrides = {field: source[var] for var, field in _ENV_OVERRIDES.items() if source.get(var)}
    return replace(Settings(), **overrides)
