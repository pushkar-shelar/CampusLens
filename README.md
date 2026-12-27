# CampusLens AI

**An offline, privacy-first university syllabus assistant that answers student questions with clickable page citations—and refuses to guess when the document does not support an answer.**

---

## Part 1: Overview (For Non-Technical Readers & Reviewers)

### What Problem Does CampusLens Solve?
University syllabus PDFs are often 100–250+ pages long and packed with dense credit tables, exam schemes, and overlapping course names across semesters. When a student asks a simple question—like *"Does this course have a practical exam, and how many credits is it?"*—a generic AI chatbot can easily mix up semesters, misread a table column, or invent a rule.

**CampusLens AI** solves this by acting like a careful academic assistant that:
1. **Works 100% offline on a standard laptop** (no cloud APIs, no internet required after setup, and zero student data leaving the device).
2. **Proves every answer with the exact PDF page and quote**—clicking a citation opens the original syllabus page image right next to the answer so a student or faculty member can verify it in seconds.
3. **Refuses to guess**—if a fact is missing from the syllabus (for example, hostel fees or an unstated rule), CampusLens clearly says *"I couldn't verify that in this syllabus"* instead of making up an answer.
4. **Asks for clarification when ambiguous**—if a course title appears in multiple semesters without a code, it prompts the user to specify.

### Key Capabilities Built in This Project
- **Offline Student Assistant (`app.py`):** A clean, keyboard-accessible web interface running locally on CPU (`Windows 11`, `16 GB RAM`, `Intel Core i7`) using a compact `1.5B`-parameter open-source language model (`qwen2.5:1.5b` via Ollama) and local sentence embeddings (`all-MiniLM-L6-v2`).
- **Controlled Retrieval Experiment (`A` vs `B`):** Compares pure semantic search (**Arm A: Dense**) against a combined semantic + exact keyword search (**Arm B: Hybrid with Reciprocal Rank Fusion**) across 25 structured questions to measure whether exact keyword matching improves accuracy on course codes and syllabus tables.
- **Separate University Pilot Ranking (`universities.xlsx`):** A transparent, citation-backed scoring workbook evaluating **25 UGC-listed Indian State Private Universities** across 8 weighted criteria (AI programmes, engineering breadth, AI research, digital infrastructure, industry partnerships, enrolment, innovation, and strategic fit), with missing-data bounds and weight-sensitivity analysis.

---

## Part 2: Technical Architecture & Engineering Guide

### System Architecture

```text
  PDF Syllabus (40+ pages)
           │
           ▼
  [campuslens/source.py]  ──► Validates PDF (non-encrypted, >=40 pages, usable text)
           │                  Extracts 1-based pdf_page blocks + PyMuPDF tables
           ▼
  [campuslens/index.py]   ──► Tokenizer-aware chunking (192 target / 32 overlap / 240 max)
           │                  Atomic build: float32 MiniLM vectors (.npy) + BM25 tokens
           ▼
  [campuslens/search.py]  ──► Arm A: Top-20 Dense dot product
           │                  Arm B: Top-20 Dense + Top-20 BM25 -> RRF (k=60) -> Top-5
           ▼
  [campuslens/answer.py]  ──► Loopback Ollama (127.0.0.1:11434, qwen2.5:1.5b, temp=0)
           │                  Strict JSON schema + verbatim quote + number/code grounding
           ▼
     Shared Service: answer(question, arm, index, runtime)
        ├──► [app.py]              (Streamlit UI + local PyMuPDF page renderer)
        ├──► [campuslens/cli.py]   (doctor, ingest, ask, evaluate, report, universities)
        └──► [campuslens/measure.py] & [campuslens/reports.py] (100ms RSS + Excel export)
```

### Repository Layout

| Path | Purpose |
|---|---|
| `app.py` | Streamlit UI (Starting, Ready, Working, Answered, Insufficient/Clarify, Error states + local PDF page inspector). |
| `campuslens/source.py` | PDF validation, 1-based page extraction, repeated margin boilerplate removal, and aligned table extraction. |
| `campuslens/index.py` | MiniLM tokenizer-bounded chunking, deterministic `chunk_id` hashing, `.npy` vector storage, BM25 token persistence, and atomic temp-dir swap. |
| `campuslens/search.py` | Arm A (dense) and Arm B (hybrid RRF) ranking, deterministic tie-breaking, span deduplication, and token-budget packing. |
| `campuslens/answer.py` | Loopback-only Ollama `/api/chat` client (`temperature=0`, `seed=42`, `num_ctx=4096`, `num_predict=320`, 3s connect / 90s deadline), strict JSON schema enforcement, and quote/number/code verification. |
| `campuslens/measure.py` | 25-question validation, odd/even A/B runner, 100 ms RSS memory sampler (app + children + Ollama), checkpoint/resume with manifest equality, and blind review shuffling. |
| `campuslens/reports.py` | Formula-driven `evaluation.xlsx` exporter with `DRAFT`/`FINAL` guards. |
| `campuslens/universities.py` | UGC private-university eligibility audit, 8-feature rubric (`C >= 80` coverage rule, `[P, P+100-C]` bounds), sensitivity check, and `universities.xlsx` exporter. |
| `config/defaults.json` | Pinned model, chunking, retrieval, evaluation, and university weight settings. |
| `tests/test_acceptance.py` | Deterministic `pytest` suite covering acceptance gates `T01–T10` and `T13–T17`. |

---

### Prerequisites & Verified Environment

- **Tested OS / Hardware:** Windows 11 Home Single Language (64-bit), 12th Gen Intel Core i7-12700H, 15.69 GiB RAM (CPU-only).
- **Python:** 3.11 (64-bit) with dependencies locked in `requirements-lock.txt`.
- **Local LLM:** Ollama (`0.40.26`) with `qwen2.5:1.5b` (1.5B parameters, `Q4_K_M`, Apache 2.0, 986 MB).
- **Local Encoder:** `sentence-transformers/all-MiniLM-L6-v2` (Apache 2.0, pinned locally in `assets/models/all-MiniLM-L6-v2`).
- **Primary Syllabus PDF:** Vidyalankar Institute of Technology, Mumbai — B.Tech Computer Engineering Programme Structure (`R-2025`, Academic Year 2025–26, `https://vit.edu.in/wp-content/uploads/2026/09/R-2025_VIT_CMPN_Autonomy-Program-Strcuture_BTech.pdf`, 64 pages, 49 tables, SHA-256 `0a0681ea514b3cf798f6d24247599f56a8b46ed98ae6621f0671b14dd2aa5f8f`). *(See `DECISIONS.md` for document profiling and geometric merged-table extraction details.)*

---

### Setup & Running Commands (Windows PowerShell)

#### 1. One-Time Online Setup
```powershell
.\setup.ps1
```
This creates `.venv` (Python 3.11), installs locked CPU dependencies, downloads `all-MiniLM-L6-v2` locally, and pulls `qwen2.5:1.5b` in Ollama.

#### 2. Ingest & Validate the Syllabus PDF
```powershell
.\.venv\Scripts\python.exe -m campuslens ingest --pdf "assets/source.pdf" `
  --title "AICTE Model Curriculum UG CSE" --university "AICTE" --scheme "Model Curriculum" --edition "Updated UG CSE"
```

#### 3. Verify Local-Only Readiness & Launch Offline UI
```powershell
.\run.ps1
```
`run.ps1` sets `HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `TRANSFORMERS_OFFLINE=1`, `STREAMLIT_BROWSER_GATHER_USAGE_STATS=false`, and `OLLAMA_NO_CLOUD=1`, runs `python -m campuslens doctor`, and starts Streamlit at `http://127.0.0.1:8501`.

#### 4. CLI Quick Reference
```powershell
# Health check
.\.venv\Scripts\python.exe -m campuslens doctor

# Single query (Arm A = dense, Arm B = hybrid RRF)
.\.venv\Scripts\python.exe -m campuslens ask --question "What are the credits for PCC CS-301 Data Structure and Algorithms?" --arm B

# Run 25-question A/B benchmark pair
.\.venv\Scripts\python.exe -m campuslens evaluate --questions inputs/questions.csv --run pair01

# Export evaluation workbook (--final requires 50/50 graded rows)
.\.venv\Scripts\python.exe -m campuslens report --run pair01 --grades inputs/grades.csv --output release/evaluation.xlsx

# Export university scoring workbook
.\.venv\Scripts\python.exe -m campuslens universities --input inputs/universities --output release/universities.xlsx

# Run deterministic acceptance tests
.\.venv\Scripts\python.exe -m pytest -q
```

---

### Verification Summary

- **Automated Acceptance Suite (`pytest -q`):** **9/9 passed** (`T01–T10`, `T13–T17`).
- **Live Local Inference (`qwen2.5:1.5b`, Arm B):**
  - Answered `"What are the credits for PCC CS-301 Data Structure and Algorithms?"` in `5.1s` with verified citation to **PDF Page 17** (`"Total Credits: 5"`).
  - Cleanly refused `"What is the hostel fee for B.Tech students?"` in `8.6s` (`status: "insufficient"`).
- **Known Limits:** At `num_predict=320`, `qwen2.5:1.5b` can truncate if it attempts to copy overly long quotes; the system prompt instructs concise quotes (`< 20 words`) and any malformed/unverified output is logged as an error or suppressed rather than guessed.

---

### Licences
- `qwen2.5:1.5b` & `all-MiniLM-L6-v2`: Apache 2.0
- `PyMuPDF`: AGPL-3.0 (or commercial); `numpy`, `rank-bm25`, `requests`, `streamlit`, `psutil`, `openpyxl`, `pytest`: OSS (MIT/BSD/Apache-2.0)
- Syllabus PDF: Public AICTE Model Curriculum (`aicte.gov.in`)
