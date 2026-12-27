# CampusLens AI — Engineering Decisions

## D01: Primary Syllabus Source Selection (M1)
- **Context:** `CampusLens_Build.md` Section 05 lists `https://mu.ac.in/wp-content/uploads/2021/10/6.15-T.E.-Comp-engg-Sem.-V-VI1.pdf` as the candidate syllabus, with explicit fallback to an official AICTE model curriculum if unavailable.
- **Observation:** The `mu.ac.in` URL returned `HTTP 404 Not Found` on 2026-12-27, and third-party mirror `munotes.in` returned `HTTP 403 Forbidden` to automated clients.
- **Decision:** Selected the official **AICTE Updated Model Curriculum for UG Degree Course in Computer Science and Engineering** (`https://www.aicte.gov.in/sites/default/files/Updated-AICTE%20-%20UG%20CSE.pdf`, 3,926,004 bytes), which downloaded cleanly with `HTTP 200`.
- **Impact & Test Coverage:** All PDF validation, page-number preservation, and table-alignment checks in `campuslens/source.py` remain identical and are covered by `T01`, `T02`, and `T03` in `tests/test_acceptance.py`. If the user later supplies the local Mumbai University PDF at `assets/source.pdf`, running `python -m campuslens ingest --pdf "assets/source.pdf"` rebuilds the index atomically.

## D02: Exact Vector Backend (M1)
- **Context:** Section 04 permits exact NumPy dot products over normalized 384-dimensional MiniLM vectors instead of a native vector database for a single syllabus.
- **Decision:** Implemented exact `float32` matrix-vector dot products (`vectors @ query_vec`) persisted as `vectors.npy` (`allow_pickle=False`), paired with `BM25Okapi` (`k1=1.5`, `b=0.75`) over saved tokens.
- **Impact & Test Coverage:** Zero native vector-DB build issues on Windows 11 CPU; deterministic tie-breaking verified in `T05` and `T06`.

## D03: University Evidence Coverage & Missing-Value Discipline (M5)
- **Context:** Section 13–15 requires 25 UGC-listed State Private Universities, distinguishing verified zero from missing evidence, and excluding rows with coverage `C < 80` from the final 25 ranking until researched.
- **Decision:** Populated `inputs/universities/institutions.csv` with 25 verified UGC-listed State Private Universities and recorded only directly verified public evidence in `inputs/universities/evidence.csv` (leaving unverified features blank rather than guessing). Consequently, `universities.xlsx` exports as `DRAFT` until the remaining feature evidence is verified to `C >= 80` across all 25 institutions.
- **Impact & Test Coverage:** Missing-value handling, coverage threshold `>= 80`, bounds `[P, P + 100 - C]`, and weight sensitivity are verified in `T16` and `T17`.
