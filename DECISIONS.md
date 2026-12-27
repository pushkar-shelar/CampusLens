# CampusLens AI — Engineering Decisions

## D01: Primary Syllabus Source Selection (M1)
- **Context:** The original brief proposed `6.15-T.E.-Comp-engg-Sem.-V-VI1.pdf` (University of Mumbai), which returned `HTTP 404` during setup.
- **Decision:** Finalized the official **Vidyalankar Institute of Technology (VIT Mumbai) B.Tech Computer Engineering Programme Structure (R-2025, Academic Year 2025–26)** (`R-2025_VIT_CMPN_Autonomy-Program-Strcuture_BTech.pdf`, `https://vit.edu.in/wp-content/uploads/2026/09/R-2025_VIT_CMPN_Autonomy-Program-Strcuture_BTech.pdf`, 64 pages, SHA-256 `0a0681ea514b3cf798f6d24247599f56a8b46ed98ae6621f0671b14dd2aa5f8f`).
- **Impact & Test Coverage:** All PDF validation, page-number preservation, and table-alignment checks are covered by `T01–T03` in `tests/test_acceptance.py`.

## D02: Geometric Merged-Header Table Extraction (Phase 1–2)
- **Context:** Profiling all 64 pages of the VIT R-2025 PDF revealed 49 tables across 41 pages with 3–5 row merged headers (`Offered in > Fall/Spring/Summer/Winter`, `Hours Per Week > Theory/Practical/Tutorial`, `Assessment Guidelines (Marks) > Total ISA/MSE/ESE/Total Marks`) and `"To be continued…"` multi-page continuations (Pages 20–27). Naive string-grid extraction caused column misalignment.
- **Decision:** Upgraded `campuslens/source.py` (`EXTRACTION_VERSION = "2.0.0"`) to partition header vs. data rows and map every data cell to its composite header column via horizontal bounding-box (`x0, x1`) overlap, with header inheritance across `"To be continued"` page boundaries.
- **Impact & Test Coverage:** Preserves exact column alignment, units, and course codes without hardcoding VIT-specific schemas; covered by `T03` in `tests/test_acceptance.py`.

## D03: Exact Vector Backend & Deterministic Calculations (Phase 2–3)
- **Context:** Section 04 permits exact NumPy dot products over normalized 384-dimensional MiniLM vectors for a single syllabus.
- **Decision:** Persisted exact `float32` vectors (`vectors.npy`, `allow_pickle=False`) paired with `BM25Okapi` (`k1=1.5`, `b=0.75`), and attached `structured_row` metadata to `table_row` chunks so `campuslens/answer.py` can compute deterministic credit sums/counts over retrieved rows.
- **Impact & Test Coverage:** Zero native vector-DB build issues on Windows 11 CPU; deterministic tie-breaking and validation verified in `T05–T07`.

## D04: University Evidence Coverage & Missing-Value Discipline (M5)
- **Context:** Section 13–15 requires 25 UGC-listed State Private Universities, distinguishing verified zero from missing evidence, and excluding rows with coverage `C < 80` from the final 25 ranking until researched.
- **Decision:** Populated `inputs/universities/institutions.csv` with 25 verified UGC-listed State Private Universities and recorded only directly verified public evidence in `inputs/universities/evidence.csv` (leaving unverified features blank). `release/universities.xlsx` exports as `DRAFT` until remaining feature evidence reaches `C >= 80`.
- **Impact & Test Coverage:** Missing-value handling, coverage threshold `>= 80`, bounds `[P, P + 100 - C]`, and weight sensitivity are verified in `T16` and `T17`.

## D05: Gradio UI Framework
- **Context:** The initial guide suggested Streamlit, but the applicant requested Gradio for the interactive educational workspace.
- **Decision:** Implemented `app.py` with `gradio.Blocks` bound strictly to `127.0.0.1:7860` (`GRADIO_ANALYTICS_ENABLED=False`), preserving the shared `answer()` service boundary, bounded PDF page image cache with PyMuPDF evidence highlighting, and the Evaluation & University Dashboard tab.
- **Impact & Test Coverage:** Zero change to `campuslens/` core modules, CLI, or `pytest` acceptance tests; `run.ps1` and `setup.ps1` updated accordingly.
