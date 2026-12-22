from types import SimpleNamespace

import pytest

from railrag.context import build_context
from railrag.generator import (
    NO_ANSWER,
    ClaudeGenerator,
    ExtractiveGenerator,
    GenerationError,
    cited_numbers,
    make_generator,
)
from railrag.config import Settings


@pytest.fixture()
def results(retriever):
    return retriever.retrieve("Why did locomotive 4410 keep overheating?")


def test_build_context_numbers_sources(results):
    context, citations = build_context(results, max_chars=6000)
    assert [c.number for c in citations] == list(range(1, len(citations) + 1))
    assert "[1]" in context
    assert citations[0].doc_id in context


def test_build_context_respects_budget(results):
    context, citations = build_context(results, max_chars=400)
    assert len(citations) >= 1
    assert len(context) <= 400 + 200  # one block may carry its header


def test_cited_numbers():
    assert cited_numbers("Blower failed [1] and filter clogged [2][3].") == frozenset({1, 2, 3})
    assert cited_numbers("No citations here") == frozenset()


def test_extractive_generator_quotes_sources(results):
    answer = ExtractiveGenerator().generate("Why?", results)
    assert not answer.abstained
    assert answer.model == "extractive"
    assert cited_numbers(answer.text) <= {c.number for c in answer.citations}


def test_extractive_generator_abstains_without_results():
    answer = ExtractiveGenerator().generate("Why?", ())
    assert answer.abstained
    assert answer.text == NO_ANSWER


class _FakeMessages:
    def __init__(self, text=None, error=None):
        self.text, self.error, self.calls = text, error, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.text)])


def _client(messages):
    return SimpleNamespace(messages=messages)


def test_claude_generator_sends_grounded_prompt(results):
    msgs = _FakeMessages(text="The inertial filter was clogged [2].")
    answer = ClaudeGenerator(_client(msgs), model="claude-haiku-5-5").generate("Why?", results)
    call = msgs.calls[0]
    assert call["model"] == "claude-haiku-5-5"
    assert "only" in call["system"].lower()
    assert "[1]" in call["messages"][0]["content"]
    assert answer.text.endswith("[2].")
    assert not answer.abstained


def test_claude_generator_detects_abstention(results):
    msgs = _FakeMessages(text=NO_ANSWER)
    answer = ClaudeGenerator(_client(msgs), model="m").generate("CEO?", results)
    assert answer.abstained


def test_claude_generator_drops_invalid_citations(results):
    msgs = _FakeMessages(text="Made up [99].")
    answer = ClaudeGenerator(_client(msgs), model="m").generate("Why?", results)
    assert answer.invalid_citations == frozenset({99})


def test_claude_generator_wraps_api_errors(results):
    msgs = _FakeMessages(error=RuntimeError("boom"))
    with pytest.raises(GenerationError, match="boom"):
        ClaudeGenerator(_client(msgs), model="m").generate("Why?", results)


def test_claude_generator_skips_call_without_results():
    msgs = _FakeMessages(text="unused")
    answer = ClaudeGenerator(_client(msgs), model="m").generate("Why?", ())
    assert answer.abstained and msgs.calls == []


def test_make_generator_falls_back_without_key():
    assert isinstance(make_generator(Settings(), api_key=None), ExtractiveGenerator)
    assert isinstance(make_generator(Settings(), api_key="sk-test"), ClaudeGenerator)
