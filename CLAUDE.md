# rail-ops-rag

Hybrid-search RAG over (synthetic) rail maintenance records.

- Python package: `railrag/`. Entry points: `python -m railrag {ingest,search,ask,eval}` and `python -m railrag.mcp_server`.
- Tests: `.venv/bin/python -m pytest -m "not slow"` (fast, fake embedders). `-m slow` loads the real models.
- After changing retrieval code, run the `retrieval-evaluator` sub-agent and compare with `eval/results.md`.
- For questions about assets, fault codes or mileposts, use the `incident-investigator` skill and the `rail-ops-rag` MCP tools, and cite `doc_id`s.
- Keep modules small and dataclasses frozen. All corpus data is fictional; never add real company data.
