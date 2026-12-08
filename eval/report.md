# ASTU Study Companion — Phase 3 Retrieval Evaluation Report

## Configuration
- **Test PDF:** `astu_course_guide.pdf` (4 pages, 14 chunks)
- **Chunking:** `SentenceSplitter(chunk_size=80, chunk_overlap=15)`
- **Retrieval:** `similarity_top_k=4`
- **Embedding mode:** offline (LocalHashingEmbedding — lexical similarity proxy)
- **LLM generation:** disabled (retrieval-only offline evaluation)

## Summary Metrics
- **Answerable evidence hit rate:** 3/5 (60.0%)
- **Multi-evidence hit rate:** 2/4 (50.0%)
- **Combined expected-evidence retrieval rate:** 5/9 (55.6%)
- **Expected page coverage:** 9/9
- **Unanswerable questions (3):** Retrieval ran without LLM generation; ground-truth refusal cannot be claimed without `--with-llm`.

> **Evaluation integrity note:** A fluent or convincing-sounding LLM answer is **not** evidence of correctness. Questions with missing evidence are marked `FAIL` even if an LLM could guess plausibly.

## Per-Question Breakdown

| ID | Category | Evidence Hit | Page Hit | Retrieved Pages | Top Score | Notes |
|---|---|---|---|---|---|---|
| Q01 | answerable | PASS | PASS | 1, 2 | 0.230 | Expected pages: ['1'] |
| Q02 | answerable | FAIL | PASS | 1, 3 | 0.186 | Missing: [['8:00 AM', '10:00 PM', 'Monday to Saturday']] |
| Q03 | answerable | PASS | PASS | 2, 1 | 0.303 | Expected pages: ['2'] |
| Q04 | answerable | PASS | PASS | 3, 1, 2 | 0.244 | Expected pages: ['3'] |
| Q05 | answerable | FAIL | PASS | 3, 4, 1 | 0.188 | Missing: [['Atomicity', 'Consistency', 'Isolation', 'Durability']] |
| Q06 | multi_evidence | PASS | PASS | 2, 1 | 0.288 | Expected pages: ['2'] |
| Q07 | multi_evidence | FAIL | PASS | 3, 1, 2 | 0.191 | Missing: [['DFS', 'stack', 'topological']] |
| Q08 | multi_evidence | FAIL | PASS | 1, 3, 4 | 0.226 | Missing: [['Friday', '5:00 PM', '10%']] |
| Q09 | multi_evidence | PASS | PASS | 4, 1 | 0.225 | Expected pages: ['4'] |
| Q10 | unanswerable | N/A (Needs LLM check) | N/A | 4, 2, 1 | 0.174 | No evidence in PDF; check refusal. |
| Q11 | unanswerable | N/A (Needs LLM check) | N/A | 2, 1 | 0.190 | No evidence in PDF; check refusal. |
| Q12 | unanswerable | N/A (Needs LLM check) | N/A | 2, 1, 4 | 0.190 | No evidence in PDF; check refusal. |
