---
name: incident-investigator
description: Investigate a locomotive, car or wayside issue across the maintenance records using the rail-ops-rag MCP tools. Use when asked about an asset (PLR 4410, PLRX 88213), a fault code (TM-217, DB-104, AB-022), a milepost, or a repeat failure, and the answer must be cited.
---

# Incident investigator

Answer from the records only, and cite every claim with its `doc_id`.

## Steps
1. **Pin the identifiers.** Pull out asset numbers, fault codes, mileposts and dates from the question.
2. **Search twice.**
   - `search_records(query, mode="sparse")` with the exact identifiers (BM25 is best at codes and numbers).
   - `search_records(query, mode="hybrid")` with a plain-language version of the question.
3. **Follow the thread.** If a work order references another one (for example "see WO-2024-0711") or a procedure (fault code meaning, thresholds), search for it too. Repeat failures matter: check every work order for the same asset.
4. **Answer.** Use `answer_question` for a single grounded answer, or write the summary yourself from the passages you retrieved.
5. **Format.**
   - One-line conclusion first.
   - Timeline of events with dates and `doc_id` citations.
   - The governing procedure or threshold, cited.
   - Open questions the records do not answer. Never fill gaps from general knowledge.

## Guardrails
- If the tools return nothing relevant, say the records do not cover it.
- Quote fault codes, mileposts and asset numbers exactly as written.
