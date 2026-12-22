"""MCP server so Claude Code (or any MCP client) can search and query the records.

Run: python -m railrag.mcp_server   (stdio transport; see .mcp.json)
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable

from mcp.server.mcpserver import MCPServer

from railrag.config import load_settings
from railrag.index import MODES
from railrag.pipeline import RagPipeline, build_pipeline

MAX_K = 20


def search_records_impl(pipeline: RagPipeline, query: str, k: int, mode: str) -> list[dict]:
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}")
    results = pipeline.retriever.retrieve(query, mode=mode, top_k=k)
    return [
        {
            "rank": rank,
            "doc_id": r.chunk.doc_id,
            "title": r.chunk.title,
            "section": r.chunk.section,
            "text": r.chunk.text,
            "fusion_score": round(r.score, 4),
            "rerank_score": None if r.rerank_score is None else round(r.rerank_score, 4),
        }
        for rank, r in enumerate(results, start=1)
    ]


def answer_question_impl(pipeline: RagPipeline, question: str) -> dict:
    response = pipeline.ask(question)
    answer = response.answer
    return {
        "answer": answer.text,
        "abstained": answer.abstained,
        "model": answer.model,
        "sources": [
            {"number": c.number, "doc_id": c.doc_id, "title": c.title, "section": c.section}
            for c in answer.citations
        ],
    }


def create_server(pipeline_factory: Callable[[], RagPipeline]) -> MCPServer:
    server = MCPServer(
        "rail-ops-rag",
        instructions="Search and answer questions over rail maintenance records. Cite doc_id values.",
        log_level="WARNING",
    )
    get_pipeline = lru_cache(maxsize=1)(pipeline_factory)

    @server.tool()
    def search_records(query: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
        """Search rail maintenance records, procedures and route profiles.

        mode: "hybrid" (default, dense + BM25 fused with RRF, then re-ranked),
        "dense" (semantic only) or "sparse" (exact keywords such as fault codes and mileposts).
        Returns ranked passages with doc_id so findings can be cited.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        return search_records_impl(get_pipeline(), query, k, mode)

    @server.tool()
    def answer_question(question: str) -> dict:
        """Answer a question using only the records, with numbered source citations.

        Returns abstained=true when the records do not contain the answer.
        """
        return answer_question_impl(get_pipeline(), question)

    return server


def main() -> None:
    create_server(lambda: build_pipeline(load_settings())).run()


if __name__ == "__main__":
    main()
