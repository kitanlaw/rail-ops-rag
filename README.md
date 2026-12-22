# rail-ops-rag

A small, production-shaped RAG pipeline over rail maintenance records. It runs hybrid dense + BM25 retrieval in Qdrant, fuses the two with RRF, re-ranks with a cross-encoder, and answers with Claude citing numbered sources. A retrieval evaluation harness compares each stage, and an MCP server, skill, sub-agent and hook let Claude Code use the pipeline as a tool.

> **All data is synthetic.** The 24 documents in `data/corpus/` (work orders, procedures, route profiles, a reliability report and an incident summary for the fictional "Prairie Line Railway") were written for this demo. None of it is real railroad data.

## Why this design

Maintenance questions mix two kinds of language:

- **Exact identifiers:** fault code `TM-217`, asset `PLR 4410`, milepost `312.4`. Dense embeddings blur these. BM25 matches them exactly.
- **Plain-language symptoms:** "the engine would not produce power on a freezing morning". BM25 misses the paraphrase. Dense embeddings catch it.

So the pipeline runs both searches, fuses the rankings, then uses a cross-encoder to read each candidate against the question.

```
 markdown docs ──► section-aware chunker ──► Qdrant collection
                    (title + heading            ├─ "dense": bge-small-en-v1.5 (384-d, cosine)
                     prefixed to each chunk)    └─ "bm25":  sparse vectors, IDF applied by Qdrant

 question ──► dense top-20 ─┐
          └─► BM25 top-20 ──┴─► RRF fusion ──► cross-encoder re-rank ──► top-5
                                                                           │
                       numbered context [1]..[n] within a char budget ◄────┘
                                          │
                     Claude (grounded prompt, must cite, may abstain)
                     or extractive fallback when no API key is set
```

## Results

`python -m railrag eval -k 3` over 22 labelled questions (2 unanswerable questions are excluded from retrieval scoring). Metrics are document-level.

| Config | Recall@3 | MRR@3 | Hit@1 | Recall@3 (paraphrase) |
|---|---|---|---|---|
| dense | 0.96 | 0.95 | 0.91 | 0.89 |
| sparse (BM25) | 0.94 | 0.95 | 0.95 | 0.89 |
| hybrid (RRF) | 0.96 | 1.00 | 1.00 | 0.89 |
| **hybrid + rerank** | **1.00** | 0.98 | 0.95 | **1.00** |

Full table with every question kind: [`eval/results.md`](eval/results.md).

What the numbers say:
- **Hybrid fusion fixes ranking.** Each single retriever puts the right document first about 91 to 95% of the time. RRF puts it first every time.
- **Re-ranking fixes coverage.** Only the cross-encoder pulls every relevant document for the multi-document paraphrase questions into the top 3. It costs a little Hit@1 (0.95 vs 1.00), the usual recall vs precision trade.
- **A re-ranker score is not a confidence score.** I tested using the top re-rank score as an "I don't know" gate. The two unanswerable questions scored *higher* than two legitimate paraphrased questions, so any threshold would refuse real questions. Abstention is left to the LLM's grounded prompt and measured separately.

The corpus is small, so these numbers show the method and the relative effect of each stage. They are not a benchmark.

## Answer checks (faithfulness proxies)

`python -m railrag eval --answers` also scores generated answers:

| Check | What it catches |
|---|---|
| Answered | Answerable questions that got a real answer |
| Correct abstention | Unanswerable questions where the model said it did not know |
| Valid citations | Answers that only cite sources that were actually provided (no invented `[9]`) |
| Cites a relevant document | Answers citing at least one labelled relevant document |

These are deterministic and cheap enough to run in CI. They only mean something with `ANTHROPIC_API_KEY` set: extractive mode builds its own citations and always quotes something, so the report labels its scores as not meaningful rather than presenting a misleading 1.00 / 0.00.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m railrag ingest                 # downloads small ONNX models on first run, builds .qdrant/
.venv/bin/python -m railrag search "TM-217 repeat failure" --mode sparse
.venv/bin/python -m railrag ask "Which rail car had two hot box alarms within a year?"
.venv/bin/python -m railrag eval -k 3 --answers
```

Set `ANTHROPIC_API_KEY` to get Claude-written answers. Without it, `ask` returns the top passages verbatim with citations. Everything else runs fully local on CPU.

## Claude Code integration

| Piece | File | Role |
|---|---|---|
| MCP server | `railrag/mcp_server.py`, `.mcp.json` | Exposes `search_records(query, k, mode)` and `answer_question(question)` over stdio |
| Skill | `.claude/skills/incident-investigator/SKILL.md` | Playbook for investigating an asset or fault: exact-ID BM25 search, then hybrid, follow linked work orders, cited timeline |
| Sub-agent | `.claude/agents/retrieval-evaluator.md` | Re-runs the benchmark after retrieval changes and flags regressions against `eval/results.md` |
| Hook | `.claude/hooks/run-unit-tests.py` | After any edit to `railrag/` or `tests/`, runs the fast tests and blocks on failure |

Open the repo in Claude Code and ask "investigate PLR 4410's repeat failures". The skill drives the MCP tools and returns a cited timeline.

## Layout

```
railrag/
  corpus.py        frontmatter markdown loader, validation
  chunking.py      section split + sentence-packed windows with overlap
  embedders.py     Protocols + FastEmbed dense / BM25 / cross-encoder
  index.py         Qdrant collection, dense / sparse / hybrid (RRF) search
  retriever.py     candidate search -> re-rank -> top-k
  context.py       numbered context assembly under a char budget
  generator.py     Claude grounded generation, citation checks, extractive fallback
  pipeline.py      wiring
  eval/            dataset, metrics (recall@k, MRR, hit@1), config runner, answer checks
  mcp_server.py    MCP tools
  cli.py           ingest | search | ask | eval
tests/unit/        fast tests with fake embedders (no model downloads)
tests/integration/ real-model quality bar (pytest -m slow)
```

## Tests

```bash
.venv/bin/python -m pytest -m "not slow" --cov    # 65 tests, ~2s, 95% coverage
.venv/bin/python -m pytest -m slow                # real models, asserts recall and MRR floors
```

The embedders sit behind small Protocols, so unit tests swap in deterministic fakes, and moving to Azure AI Search, Databricks Vector Search or Azure OpenAI embeddings means a new class rather than a rewrite.

## Production next steps

- Swap the local Qdrant for a managed index (Qdrant Cloud, Azure AI Search hybrid, or Databricks Vector Search) and run ingestion as a scheduled job with incremental upserts keyed on `chunk_id`.
- Build into a staging collection and swap an alias on success. Today the index self-heals instead: on startup it re-chunks the corpus (cheap) and rebuilds if the stored chunk count or vector size does not match.
- Add metadata filters (asset, date range, subdivision) to the query. The payload already carries them.
- Grow the eval set from real user questions and add an LLM-judged faithfulness score alongside the deterministic checks.
- Track retrieval and answer metrics per release in CI using the retrieval-evaluator agent's output.

## License

MIT
