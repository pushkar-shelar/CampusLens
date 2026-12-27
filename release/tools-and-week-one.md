# CampusLens AI — Tools, Effort & Week-One Plan (DRAFT)

- **Author:** Pushkar Shelar (AI & Data Science Intern Applicant, Mumbai)
- **Date:** 27 December 2026
- **Status:** DRAFT — Update with final measured timings, 25-question benchmark observations, and recorded effort before submission.

## Tools & AI Assistance Used
- **Local Runtime Stack:** Python 3.11 (64-bit), PyMuPDF (`fitz`), NumPy, `sentence-transformers` (`all-MiniLM-L6-v2` on CPU Torch), `rank-bm25`, `requests`, Streamlit, `psutil`, `openpyxl`, `pytest`, and Ollama (`qwen2.5:1.5b`, `OLLAMA_NO_CLOUD=1`).
- **AI Assistance:** Used an AI coding agent to scaffold the `campuslens` Python package, Streamlit UI, Excel workbook exporters, and deterministic `pytest` acceptance suite (`T01`–`T17`), followed by direct verification of commands, tests, and outputs.

## Key Engineering Trade-Off
- **Strict Verbatim Grounding vs. Recall:** Enforcing exact whitespace-normalized substring matching for quotes and rejecting any claim with ungrounded numbers or course codes reduces hallucination risk at the cost of converting partially valid model outputs into `insufficient` refusals when the 1.5B model paraphrases a table cell.

## Proposed Week-One Plan
1. Collect faculty-approved syllabus questions and expand edge-case coverage for multi-page merged tables.
2. Audit and refine table-header preservation on complex credit/examination schemes where PyMuPDF cells span multiple rows.
3. Tune chunking/BM25 tokenization against a held-out development set to address the weakest observed retrieval failure mode without overfitting the frozen evaluation pair.
4. Complete full 8-feature public evidence verification (`C >= 80`) across all 25 UGC-listed private universities for the pilot shortlist.
