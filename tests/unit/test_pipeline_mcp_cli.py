import asyncio

import pytest

from railrag import cli
from railrag.generator import ExtractiveGenerator
from railrag.mcp_server import answer_question_impl, create_server, search_records_impl
from railrag.pipeline import RagPipeline


@pytest.fixture()
def pipeline(retriever):
    return RagPipeline(retriever, ExtractiveGenerator())


def test_pipeline_ask_returns_answer_and_sources(pipeline):
    response = pipeline.ask("What caused fault AB-022 on PLR 3302?")
    assert response.results
    assert response.answer.citations
    assert not response.answer.abstained


def test_pipeline_rejects_blank_question(pipeline):
    with pytest.raises(ValueError):
        pipeline.ask("  ")


def test_search_records_impl_shapes_output(pipeline):
    rows = search_records_impl(pipeline, "hot box milepost 312.4", k=3, mode="hybrid")
    assert len(rows) == 3
    assert {"rank", "doc_id", "title", "section", "text", "fusion_score", "rerank_score"} <= set(rows[0])
    assert rows[0]["rank"] == 1


def test_search_records_impl_validates_k(pipeline):
    with pytest.raises(ValueError):
        search_records_impl(pipeline, "x", k=0, mode="hybrid")
    with pytest.raises(ValueError):
        search_records_impl(pipeline, "x", k=50, mode="hybrid")


def test_answer_question_impl(pipeline):
    out = answer_question_impl(pipeline, "What is the speed limit inside Fort Worth yard?")
    assert set(out) == {"answer", "abstained", "model", "sources"}
    assert out["sources"][0]["number"] == 1


def test_create_server_registers_tools(pipeline):
    server = create_server(lambda: pipeline)
    assert server.name == "rail-ops-rag"
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"search_records", "answer_question"}


def test_server_tools_run_end_to_end(pipeline):
    server = create_server(lambda: pipeline)
    out = asyncio.run(server.call_tool("search_records", {"query": "AB-022", "k": 2}))
    assert "AB-022" in str(out) or "wo-2024-0802" in str(out)
    with pytest.raises(Exception):
        asyncio.run(server.call_tool("search_records", {"query": "x", "mode": "bogus"}))


def test_cli_search_and_ask(monkeypatch, capsys, pipeline):
    monkeypatch.setattr(cli, "_load_pipeline", lambda settings, rebuild=False: pipeline)
    assert cli.main(["search", "TM-217", "-k", "2"]) == 0
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith(("1.", "2."))]
    assert len(lines) == 2
    assert cli.main(["ask", "What does fault code TM-217 mean?"]) == 0
    out = capsys.readouterr().out
    assert "Sources" in out


def test_cli_eval_writes_report(monkeypatch, tmp_path, capsys, pipeline):
    monkeypatch.setattr(cli, "_load_pipeline", lambda settings, rebuild=False: pipeline)
    report = tmp_path / "results.md"
    assert cli.main(["eval", "--out", str(report), "--answers"]) == 0
    text = report.read_text()
    assert text.startswith("# Retrieval evaluation")
    assert "## Answer checks" in text


def test_cli_reports_errors(monkeypatch, capsys):
    def boom(settings, rebuild=False):
        raise FileNotFoundError("corpus missing")

    monkeypatch.setattr(cli, "_load_pipeline", boom)
    assert cli.main(["ask", "anything"]) == 1
    assert "corpus missing" in capsys.readouterr().err
