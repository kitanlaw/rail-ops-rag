from railrag.eval.answer_eval import evaluate_answers, format_answer_report
from railrag.eval.dataset import EvalCase
from railrag.generator import NO_ANSWER, Answer, ExtractiveGenerator
from railrag.pipeline import RagPipeline


class _AlwaysAnswers:
    """Never abstains, and cites a source that does not exist."""

    model = "fake"

    def generate(self, question, results):
        return Answer("Confident guess [1][9].", (), self.model, abstained=False, invalid_citations=frozenset({9}))


CASES = (
    EvalCase("a1", "What caused fault AB-022 on PLR 3302?", frozenset({"wo-2024-0802"}), "keyword"),
    EvalCase("u1", "Who is the CEO of Prairie Line Railway?", frozenset(), "unanswerable"),
)


def test_extractive_answers_are_grounded_but_never_abstain(retriever):
    score = evaluate_answers(RagPipeline(retriever, ExtractiveGenerator()), CASES)
    assert score.answered == 1.0          # answered the answerable question
    assert score.abstained == 0.0         # extractive mode cannot abstain on its own
    assert score.valid_citations == 1.0
    assert score.cites_relevant == 1.0


def test_hallucinating_generator_is_penalised(retriever):
    score = evaluate_answers(RagPipeline(retriever, _AlwaysAnswers()), CASES)
    assert score.valid_citations == 0.0
    assert score.abstained == 0.0


def test_format_answer_report(retriever):
    score = evaluate_answers(RagPipeline(retriever, ExtractiveGenerator()), CASES)
    report = format_answer_report(score)
    assert "Correct abstention" in report and "extractive" in report


def test_no_answer_constant_is_stable():
    assert NO_ANSWER.startswith("I don't know")
