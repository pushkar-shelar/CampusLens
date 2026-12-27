# CampusLens AI — Video Outlines (For Applicant Recording)

> Note: The applicant (Pushkar Shelar) records both videos directly. Do not read from a script in the personal video.

---

## 1. Three-Minute Demo for a Vice Chancellor / CTO

- **0:00–0:25 | The Student's Problem:**
  - Introduce the real campus problem: a student needs to check course credits, exam schemes, or prerequisites inside a long, dense syllabus PDF.
  - Show the syllabus title, official edition, and page count in CampusLens. Explain why a confident wrong answer (or wrong semester/scheme) harms students and faculty.
- **0:25–1:05 | Cited Answer & Page Inspector:**
  - Ask a direct question (e.g., credits or topics for a specific course code).
  - Click the `PDF Page X` citation button, show the verbatim quoted passage, and point to the exact row/sentence in the rendered PDF page image.
- **1:05–1:40 | Harder Case (Multi-Source / Course Code):**
  - Ask a harder question requiring table alignment or course-code precision (Arm B: Hybrid Dense + BM25).
  - Switch between two cited pages in the Evidence panel (noting no re-inference occurs when toggling sources).
- **1:40–2:10 | Offline Guarantee & Honest Refusal:**
  - Show network disconnected (Wi-Fi off / loopback only).
  - Ask a fresh in-scope question, then ask an out-of-scope question (e.g., hostel fee or unstated rule) and show the clean refusal: *"I couldn't verify that in this syllabus."*
- **2:10–2:40 | Measured Results & Boundaries:**
  - Present observed accuracy, hallucination rate, median/p95 latency, peak RAM (with denominators from `evaluation.xlsx`), and one real observed failure from `Failure Review`.
  - Explain clearly what stays on the laptop (all text, embeddings, inference, page rendering) vs. one-time online setup.
- **2:40–3:00 | Departmental Pilot Proposal:**
  - Propose a 1-department pilot tracking: (1) time to verified answer, (2) rate of incorrect guidance, and (3) faculty correction rate.

---

## 2. Separate Personal Introduction Video (1–2 Minutes, Face Visible)

- **Identity:** Third-year Computer Engineering student at VIT Mumbai.
- **Reliability Mindset:** Briefly connect prior NIC work to why reliability, traceability, and refusal-over-guessing matter in CampusLens.
- **Why This Role & Assignment Achievement:** Explain why the Reducate.ai AI & Data Science Intern role fits, and share one genuine technical observation from testing CampusLens (e.g., how BM25+RRF vs. Dense behaves on course codes, or how strict quote verification caught an unsupported claim).
- **Availability:** State when you can join.
