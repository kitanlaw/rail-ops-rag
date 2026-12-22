"""Compare retrieval configurations on the labelled question set."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import mean
from typing import Mapping, Sequence

from railrag.eval.dataset import EvalCase
from railrag.eval.metrics import hit_at_k, recall_at_k, reciprocal_rank, unique_in_order
from railrag.retriever import Retriever


@dataclass(frozen=True)
class RetrievalConfig:
    name: str
    mode: str
    rerank: bool


CONFIGS: tuple[RetrievalConfig, ...] = (
    RetrievalConfig("dense", "dense", False),
    RetrievalConfig("sparse (BM25)", "sparse", False),
    RetrievalConfig("hybrid (RRF)", "hybrid", False),
    RetrievalConfig("hybrid + rerank", "hybrid", True),
)


@dataclass(frozen=True)
class ConfigScore:
    name: str
    recall: float
    mrr: float
    hit1: float
    questions: int
    by_kind: Mapping[str, float]  # recall@k per question kind


def _ranked_docs(retriever: Retriever, case: EvalCase, config: RetrievalConfig, depth: int) -> tuple[str, ...]:
    results = retriever.retrieve(case.question, mode=config.mode, rerank=config.rerank, top_k=depth)
    return unique_in_order(r.chunk.doc_id for r in results)


def _score_config(retriever: Retriever, cases: Sequence[EvalCase], config: RetrievalConfig, k: int) -> ConfigScore:
    recalls, rrs, hits = [], [], []
    by_kind: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        # chunks collapse to documents, so fetch extra chunks to fill k distinct documents
        ranked = _ranked_docs(retriever, case, config, depth=k * 3)
        recall = recall_at_k(ranked, case.relevant, k)
        recalls.append(recall)
        rrs.append(reciprocal_rank(ranked, case.relevant, k))
        hits.append(hit_at_k(ranked, case.relevant, 1))
        by_kind[case.kind].append(recall)
    return ConfigScore(
        name=config.name,
        recall=mean(recalls),
        mrr=mean(rrs),
        hit1=mean(hits),
        questions=len(cases),
        by_kind={kind: mean(vals) for kind, vals in sorted(by_kind.items())},
    )


def evaluate(retriever: Retriever, cases: Sequence[EvalCase], k: int = 5) -> tuple[ConfigScore, ...]:
    """Score every config. Unanswerable questions are skipped (they test the generator, not retrieval)."""
    answerable = [c for c in cases if c.answerable]
    return tuple(_score_config(retriever, answerable, config, k) for config in CONFIGS)


def format_report(scores: Sequence[ConfigScore], k: int) -> str:
    kinds = sorted({kind for s in scores for kind in s.by_kind})
    header = f"| Config | Recall@{k} | MRR@{k} | Hit@1 | " + " | ".join(f"Recall@{k} ({kd})" for kd in kinds) + " |"
    divider = "|" + "---|" * (4 + len(kinds))
    rows = [
        f"| {s.name} | {s.recall:.2f} | {s.mrr:.2f} | {s.hit1:.2f} | "
        + " | ".join(f"{s.by_kind.get(kd, 0.0):.2f}" for kd in kinds)
        + " |"
        for s in scores
    ]
    return "\n".join([header, divider, *rows])
