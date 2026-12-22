# Retrieval evaluation

22 answerable questions scored (2 unanswerable skipped). Metrics are document-level.

| Config | Recall@3 | MRR@3 | Hit@1 | Recall@3 (keyword) | Recall@3 (lookup) | Recall@3 (multi_doc) | Recall@3 (paraphrase) |
|---|---|---|---|---|---|---|---|
| dense | 0.96 | 0.95 | 0.91 | 1.00 | 0.96 | 1.00 | 0.89 |
| sparse (BM25) | 0.94 | 0.95 | 0.95 | 1.00 | 0.92 | 1.00 | 0.89 |
| hybrid (RRF) | 0.96 | 1.00 | 1.00 | 1.00 | 0.96 | 1.00 | 0.89 |
| hybrid + rerank | 1.00 | 0.98 | 0.95 | 1.00 | 1.00 | 1.00 | 1.00 |

## Answer checks

> Extractive mode (no ANTHROPIC_API_KEY): it quotes passages and builds citations itself, so these scores are not meaningful. Set the key to evaluate Claude's answers.

| Metric (extractive) | Score |
|---|---|
| Answered (answerable questions) | 1.00 |
| Correct abstention (unanswerable) | 0.00 |
| Valid citations | 1.00 |
| Cites a relevant document | 1.00 |
