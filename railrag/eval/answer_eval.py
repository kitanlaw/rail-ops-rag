"""Answer-level checks: abstention, citation validity, and citation relevance.

These are cheap, deterministic proxies for faithfulness. A cited source that
exists and belongs to the labelled relevant set is evidence the answer is
grounded; abstaining on unanswerable questions shows the model is not guessing.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Sequence

from railrag.eval.dataset import EvalCase
from railrag.generator import cited_numbers
from railrag.pipeline import RagPipeline


@dataclass(frozen=True)
class AnswerScore:
    model: str
    answered: float | None         # answerable questions that got an answer
    abstained: float | None        # unanswerable questions where the model said it did not know
    valid_citations: float | None  # answers whose citations all point at provided sources
    cites_relevant: float | None   # answers citing at least one labelled relevant document


def _mean(values: list[float]) -> float | None:
    return mean(values) if values else None


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


EXTRACTIVE_NOTE = (
    "> Extractive mode (no ANTHROPIC_API_KEY): it quotes passages and builds citations itself, "
    "so these scores are not meaningful. Set the key to evaluate Claude's answers."
)


def evaluate_answers(pipeline: RagPipeline, cases: Sequence[EvalCase]) -> AnswerScore:
    answered, abstained, valid, relevant = [], [], [], []
    model = "unknown"
    for case in cases:
        answer = pipeline.ask(case.question).answer
        model = answer.model
        if not case.answerable:
            abstained.append(float(answer.abstained))
            continue
        answered.append(float(not answer.abstained))
        if answer.abstained:
            continue
        valid.append(float(not answer.invalid_citations))
        by_number = {c.number: c.doc_id for c in answer.citations}
        cited_docs = {by_number[n] for n in cited_numbers(answer.text) if n in by_number}
        relevant.append(float(bool(cited_docs & case.relevant)))
    return AnswerScore(model, _mean(answered), _mean(abstained), _mean(valid), _mean(relevant))


def format_answer_report(score: AnswerScore) -> str:
    table = "\n".join(
        [
            f"| Metric ({score.model}) | Score |",
            "|---|---|",
            f"| Answered (answerable questions) | {_fmt(score.answered)} |",
            f"| Correct abstention (unanswerable) | {_fmt(score.abstained)} |",
            f"| Valid citations | {_fmt(score.valid_citations)} |",
            f"| Cites a relevant document | {_fmt(score.cites_relevant)} |",
        ]
    )
    return f"{EXTRACTIVE_NOTE}\n\n{table}" if score.model == "extractive" else table
