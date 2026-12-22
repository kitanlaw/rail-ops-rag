"""Command line: railrag ingest | search | ask | eval"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from railrag.config import Settings, load_settings
from railrag.eval.answer_eval import evaluate_answers, format_answer_report
from railrag.corpus import load_corpus
from railrag.eval.dataset import check_against_corpus, load_cases
from railrag.eval.runner import evaluate, format_report
from railrag.index import MODES
from railrag.pipeline import RagPipeline, build_pipeline


def _load_pipeline(settings: Settings, rebuild: bool = False) -> RagPipeline:
    return build_pipeline(settings, rebuild=rebuild)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="railrag", description="Hybrid-search RAG over rail maintenance records")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="(Re)build the vector index from the corpus")
    for name, help_text, arg in (("search", "Show top passages", "query"), ("ask", "Answer with citations", "question")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument(arg)
        p.add_argument("--mode", choices=MODES, default="hybrid")
        p.add_argument("--no-rerank", action="store_true")
        p.add_argument("-k", type=int, default=5)
    p = sub.add_parser("eval", help="Compare retrieval configs on the labelled questions")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--out", type=Path, default=None, help="Write the markdown report here")
    p.add_argument("--answers", action="store_true", help="Also score generated answers (uses Claude if ANTHROPIC_API_KEY is set)")
    return parser


def _cmd_ingest(settings: Settings, _args) -> None:
    pipeline = _load_pipeline(settings, rebuild=True)
    print(f"Indexed {pipeline.retriever.index.count()} chunks into {settings.index_path}")


def _cmd_search(settings: Settings, args) -> None:
    pipeline = _load_pipeline(settings)
    results = pipeline.retriever.retrieve(args.query, mode=args.mode, rerank=not args.no_rerank, top_k=args.k)
    for rank, r in enumerate(results, start=1):
        print(f"{rank}. [{r.chunk.doc_id}] {r.chunk.title} > {r.chunk.section}")
        print(f"   {r.chunk.text[:200]}")


def _cmd_ask(settings: Settings, args) -> None:
    response = _load_pipeline(settings).ask(args.question, mode=args.mode, rerank=not args.no_rerank, top_k=args.k)
    print(response.answer.text)
    print("\nSources:")
    for c in response.answer.citations:
        print(f"  [{c.number}] {c.doc_id}: {c.title} > {c.section}")


def _cmd_eval(settings: Settings, args) -> None:
    pipeline = _load_pipeline(settings)
    cases = load_cases(settings.eval_path)
    check_against_corpus(cases, {d.doc_id for d in load_corpus(settings.corpus_dir)})
    scores = evaluate(pipeline.retriever, cases, k=args.k)
    scored = sum(1 for c in cases if c.answerable)
    report = (
        f"# Retrieval evaluation\n\n{scored} answerable questions scored "
        f"({len(cases) - scored} unanswerable skipped). Metrics are document-level.\n\n"
        f"{format_report(scores, args.k)}\n"
    )
    if args.answers:
        report += f"\n## Answer checks\n\n{format_answer_report(evaluate_answers(pipeline, cases))}\n"
    print(report)
    if args.out:
        args.out.write_text(report, encoding="utf-8")


_COMMANDS = {"ingest": _cmd_ingest, "search": _cmd_search, "ask": _cmd_ask, "eval": _cmd_eval}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        _COMMANDS[args.command](load_settings(), args)
    except (OSError, ValueError, RuntimeError) as exc:  # GenerationError is a RuntimeError
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
