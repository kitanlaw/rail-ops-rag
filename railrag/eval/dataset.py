"""Load the labelled question set (JSON lines)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

_REQUIRED = ("qid", "question", "relevant", "kind")


@dataclass(frozen=True)
class EvalCase:
    qid: str
    question: str
    relevant: frozenset[str]
    kind: str

    @property
    def answerable(self) -> bool:
        return bool(self.relevant)


def _parse(line: str, lineno: int) -> EvalCase:
    try:
        row = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"line {lineno}: invalid JSON ({exc.msg})") from exc
    if not isinstance(row, dict):
        raise ValueError(f"line {lineno}: expected a JSON object")
    missing = [k for k in _REQUIRED if k not in row]
    if missing:
        raise ValueError(f"line {lineno}: missing {', '.join(missing)}")
    relevant = row["relevant"]
    if not isinstance(relevant, list) or not all(isinstance(r, str) for r in relevant):
        raise ValueError(f"line {lineno}: 'relevant' must be a list of doc_id strings")
    return EvalCase(str(row["qid"]), str(row["question"]), frozenset(relevant), str(row["kind"]))


def load_cases(path: Path | str) -> tuple[EvalCase, ...]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    cases = tuple(_parse(line, n) for n, line in enumerate(lines, start=1) if line.strip())
    qids = [c.qid for c in cases]
    dupes = sorted({q for q in qids if qids.count(q) > 1})
    if dupes:
        raise ValueError(f"Duplicate qid values: {', '.join(dupes)}")
    return cases


def check_against_corpus(cases: tuple[EvalCase, ...], doc_ids: set[str]) -> None:
    """Fail fast if a label points at a document that does not exist (a typo would score 0)."""
    unknown = sorted({r for c in cases for r in c.relevant} - doc_ids)
    if unknown:
        raise ValueError(f"Eval labels reference unknown doc_ids: {', '.join(unknown)}")
