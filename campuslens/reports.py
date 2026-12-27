"""Evaluation workbook generation (evaluation.xlsx) with Excel formulas and draft/final guards."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from campuslens.measure import BenchmarkValidationError


def _load_grades(grades_csv: str | Path, mapping: dict[str, dict[str, str]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Load and validate grades.csv, joining strictly by review_id."""
    path = Path(grades_csv)
    if not path.exists():
        raise BenchmarkValidationError(f"Grades file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"review_id", "correct", "unsupported", "citation_ok", "refusal", "notes", "reviewer"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise BenchmarkValidationError(f"Grades CSV missing required columns: {sorted(required)}")
        rows = list(reader)

    joined: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        rid = (row.get("review_id") or "").strip()
        if not rid:
            continue
        if rid not in mapping:
            raise BenchmarkValidationError(f"Unknown review_id in grades.csv: {rid!r}")
        m = mapping[rid]
        key = (m["question_id"], m["arm"])
        if key in joined:
            raise BenchmarkValidationError(f"Duplicate grade for {key}")

        def _parse_flag(val: str, allow_na: bool = False) -> int | str | None:
            v = (val or "").strip()
            if v == "":
                return None
            if allow_na and v.upper() == "NA":
                return "NA"
            if v in ("0", "1"):
                return int(v)
            raise BenchmarkValidationError(f"Review {rid}: invalid flag value {v!r} (expected 0 or 1).")

        joined[key] = {
            "review_id": rid,
            "correct": _parse_flag(row.get("correct", "")),
            "unsupported": _parse_flag(row.get("unsupported", "")),
            "citation_ok": _parse_flag(row.get("citation_ok", ""), allow_na=True),
            "refusal": _parse_flag(row.get("refusal", "")),
            "notes": (row.get("notes") or "").strip(),
            "reviewer": (row.get("reviewer") or "").strip(),
        }
    return joined


def _style_header(ws: openpyxl.worksheet.worksheet.Worksheet, col_count: int) -> None:
    fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    font = Font(bold=True, color="FFFFFF")
    for c in range(1, col_count + 1):
        cell = ws.cell(row=1, column=c)
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(col_count)}1"


def _set_text_cell(ws: Any, row: int, col: int, value: Any) -> None:
    cell = ws.cell(row=row, column=col, value="" if value is None else str(value))
    cell.number_format = "@"
    cell.alignment = Alignment(vertical="top", wrap_text=True)


def _hits_all_evidence_groups(pdf_pages: list[int], groups: list[list[int]]) -> int | None:
    """Return 1 if every required page group is hit by retrieved/packed pages, 0 if not, None if absent."""
    if not groups:
        return None
    page_set = set(pdf_pages)
    return 1 if all(any(p in page_set for p in grp) for grp in groups) else 0


def export_evaluation_workbook(
    *,
    run_dir: str | Path,
    questions_csv: str | Path,
    grades_csv: str | Path | None,
    failure_review_csv: str | Path | None,
    output_xlsx: str | Path,
    require_final: bool = False,
) -> dict[str, Any]:
    """Generate evaluation.xlsx from run observations, questions, and human grades."""
    rdir = Path(run_dir)
    manifest = json.loads((rdir / "manifest.json").read_text(encoding="utf-8"))
    mapping = json.loads((rdir / "review_mapping.json").read_text(encoding="utf-8"))

    observations: dict[tuple[str, str], dict[str, Any]] = {}
    with (rdir / "observations.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                observations[(rec["question_id"], rec["arm"])] = rec

    with Path(questions_csv).open("r", encoding="utf-8-sig", newline="") as f:
        questions = list(csv.DictReader(f))

    grades: dict[tuple[str, str], dict[str, Any]] = {}
    if grades_csv and Path(grades_csv).exists():
        grades = _load_grades(grades_csv, mapping)

    complete_obs = len(observations) == 50
    complete_grades = (
        len(grades) == 50
        and all(
            g["correct"] is not None and g["unsupported"] is not None and g["refusal"] is not None
            for g in grades.values()
        )
    )
    is_fixture = bool(manifest.get("is_fixture", False))
    is_final = complete_obs and complete_grades and not is_fixture

    if require_final and not is_final:
        raise BenchmarkValidationError(
            f"Cannot export FINAL workbook: observations={len(observations)}/50, "
            f"complete_grades={complete_grades}, is_fixture={is_fixture}."
        )

    watermark = "FIXTURE" if is_fixture else ("FINAL" if is_final else "DRAFT")

    wb = openpyxl.Workbook()
    # 1. Read Me
    ws_readme = wb.active
    ws_readme.title = "Read Me"
    readme_rows = [
        ("Status", watermark),
        ("Run ID", manifest.get("run_id", "")),
        ("Model", manifest.get("model", "")),
        ("Model Digest", manifest.get("model_digest", "")),
        ("Document SHA-256", manifest.get("doc_id", "")),
        ("Environment", json.dumps(manifest.get("environment", {}))),
        ("Runtime Options", json.dumps(manifest.get("runtime_options", {}))),
        ("Timing Boundary", "Monotonic timer starts before retrieval and stops after citation validation (excludes UI & human review)."),
        ("Memory Boundary", "100 ms RSS polling across app process, children, and local Ollama processes; 1 MiB = 1,048,576 bytes."),
        ("Grading Criteria", "Accuracy requires all required facts, correct units, and supporting evidence, or clean refusal on absent items."),
        ("Missing Data Policy", "Operational errors receive 0 accuracy and are counted separately; ungraded rows remain blank in DRAFT."),
    ]
    ws_readme.append(["Field", "Value"])
    for k, v in readme_rows:
        ws_readme.append([k, v])
    _style_header(ws_readme, 2)
    ws_readme.column_dimensions["A"].width = 24
    ws_readme.column_dimensions["B"].width = 100

    # 2. Questions
    ws_q = wb.create_sheet("Questions")
    q_headers = [
        "question_id",
        "category",
        "question",
        "expected_answer",
        "required_facts",
        "evidence_groups",
        "absence_check",
        "doc_sha256",
    ]
    ws_q.append(q_headers)
    for r_idx, q in enumerate(questions, start=2):
        for c_idx, h in enumerate(q_headers, start=1):
            _set_text_cell(ws_q, r_idx, c_idx, q.get(h, ""))
    _style_header(ws_q, len(q_headers))
    for col, w in zip("ABCDEFGH", [14, 12, 42, 40, 32, 20, 28, 20]):
        ws_q.column_dimensions[col].width = w

    # 3 & 4. A Dense and B Hybrid
    arm_headers = [
        "question_id",       # A
        "category",          # B
        "status",            # C
        "answer_text",       # D
        "source_pages",      # E
        "correct",           # F
        "unsupported",       # G
        "citation_ok",       # H
        "refusal",           # I
        "elapsed_ms",        # J
        "peak_rss_mib",      # K
        "error_code",        # L
        "retrieval_hit",     # M
        "notes",             # N
        "request_id",        # O
    ]
    for arm_code, sheet_name in (("A", "A Dense"), ("B", "B Hybrid")):
        ws = wb.create_sheet(sheet_name)
        ws.append(arm_headers)
        for r_idx, q in enumerate(questions, start=2):
            qid = q["question_id"].strip()
            cat = q["category"].strip().lower()
            obs = observations.get((qid, arm_code), {})
            g = grades.get((qid, arm_code), {})
            claims = obs.get("claims", [])
            ans_text = " | ".join(c.get("text", "") for c in claims) or obs.get("clarification", "") or obs.get("status", "")
            pages_str = json.dumps(obs.get("pdf_pages", []))
            peak_mib = round(obs.get("peak_rss_bytes", 0) / 1_048_576, 2) if obs else ""

            try:
                groups = json.loads(q.get("evidence_groups") or "[]")
            except Exception:
                groups = []
            # Pages present in sent passages
            sent_pages = [int(p) for p in obs.get("pdf_pages", [])]
            hit = _hits_all_evidence_groups(sent_pages, groups)

            _set_text_cell(ws, r_idx, 1, qid)
            _set_text_cell(ws, r_idx, 2, cat)
            _set_text_cell(ws, r_idx, 3, obs.get("status", ""))
            _set_text_cell(ws, r_idx, 4, ans_text)
            _set_text_cell(ws, r_idx, 5, pages_str)
            ws.cell(row=r_idx, column=6, value=g.get("correct"))
            ws.cell(row=r_idx, column=7, value=g.get("unsupported"))
            ws.cell(row=r_idx, column=8, value=g.get("citation_ok"))
            ws.cell(row=r_idx, column=9, value=g.get("refusal"))
            ws.cell(row=r_idx, column=10, value=obs.get("elapsed_ms"))
            ws.cell(row=r_idx, column=11, value=peak_mib)
            _set_text_cell(ws, r_idx, 12, obs.get("error_code", ""))
            ws.cell(row=r_idx, column=13, value=hit)
            _set_text_cell(ws, r_idx, 14, g.get("notes", ""))
            _set_text_cell(ws, r_idx, 15, obs.get("request_id", ""))
        _style_header(ws, len(arm_headers))
        ws.column_dimensions["D"].width = 45
        ws.column_dimensions["N"].width = 30

    # 5. Comparison
    ws_cmp = wb.create_sheet("Comparison")
    ws_cmp.append(["Metric", "A Dense", "B Hybrid", "Delta (B - A)", "Notes"])
    n_q = len(questions)
    end_row = n_q + 1
    cmp_rows = [
        ("Status", watermark, watermark, "", "DRAFT/FIXTURE until 50/50 graded"),
        ("Accuracy (%)", f"=100*SUM('A Dense'!F2:F{end_row})/{n_q}", f"=100*SUM('B Hybrid'!F2:F{end_row})/{n_q}", "=C3-B3", "Percentage points"),
        ("Correct Count (/25)", f"=SUM('A Dense'!F2:F{end_row})", f"=SUM('B Hybrid'!F2:F{end_row})", "=C4-B4", "Count"),
        ("Hallucination Rate (%)", f"=100*SUM('A Dense'!G2:G{end_row})/{n_q}", f"=100*SUM('B Hybrid'!G2:G{end_row})/{n_q}", "=C5-B5", "Percentage points"),
        ("Correct Refusals (/5)", f"=SUMIFS('A Dense'!F2:F{end_row},'A Dense'!B2:B{end_row},\"absent\")", f"=SUMIFS('B Hybrid'!F2:F{end_row},'B Hybrid'!B2:B{end_row},\"absent\")", "=C6-B6", "Out of 5 absent items"),
        ("False Refusals (/20)", f"=COUNTIFS('A Dense'!B2:B{end_row},\"<>absent\",'A Dense'!I2:I{end_row},1)", f"=COUNTIFS('B Hybrid'!B2:B{end_row},\"<>absent\",'B Hybrid'!I2:I{end_row},1)", "=C7-B7", "Out of 20 answerable items"),
        ("Operational Errors", f"=COUNTIF('A Dense'!C2:C{end_row},\"error\")", f"=COUNTIF('B Hybrid'!C2:C{end_row},\"error\")", "=C8-B8", "Count"),
        ("Mean Latency All (ms)", f"=AVERAGE('A Dense'!J2:J{end_row})", f"=AVERAGE('B Hybrid'!J2:J{end_row})", "=C9-B9", "All attempts"),
        ("Mean Latency Success (ms)", f"=IFERROR(AVERAGEIF('A Dense'!C2:C{end_row},\"<>error\",'A Dense'!J2:J{end_row}),\"NA\")", f"=IFERROR(AVERAGEIF('B Hybrid'!C2:C{end_row},\"<>error\",'B Hybrid'!J2:J{end_row}),\"NA\")", "=IFERROR(C10-B10,\"NA\")", "Successful only"),
        ("Median Latency (ms)", f"=MEDIAN('A Dense'!J2:J{end_row})", f"=MEDIAN('B Hybrid'!J2:J{end_row})", "=C11-B11", "ms"),
        ("Nearest-Rank p95 Latency (ms)", f"=SMALL('A Dense'!J2:J{end_row},24)", f"=SMALL('B Hybrid'!J2:J{end_row},24)", "=C12-B12", "24th of 25 sorted"),
        ("Peak RAM (MiB)", f"=MAX('A Dense'!K2:K{end_row})", f"=MAX('B Hybrid'!K2:K{end_row})", "=C13-B13", "Max simultaneous RSS sum"),
        ("Easy Accuracy (%)", f"=100*SUMIFS('A Dense'!F2:F{end_row},'A Dense'!B2:B{end_row},\"easy\")/10", f"=100*SUMIFS('B Hybrid'!F2:F{end_row},'B Hybrid'!B2:B{end_row},\"easy\")/10", "=C14-B14", "10 easy questions"),
        ("Hard Accuracy (%)", f"=100*SUMIFS('A Dense'!F2:F{end_row},'A Dense'!B2:B{end_row},\"hard\")/10", f"=100*SUMIFS('B Hybrid'!F2:F{end_row},'B Hybrid'!B2:B{end_row},\"hard\")/10", "=C15-B15", "10 hard questions"),
        ("Citation Accuracy", f"=IF(COUNTIF('A Dense'!H2:H{end_row},\"<>NA\")=0,\"NA\",COUNTIF('A Dense'!H2:H{end_row},1)/COUNTIF('A Dense'!H2:H{end_row},\"<>NA\"))", f"=IF(COUNTIF('B Hybrid'!H2:H{end_row},\"<>NA\")=0,\"NA\",COUNTIF('B Hybrid'!H2:H{end_row},1)/COUNTIF('B Hybrid'!H2:H{end_row},\"<>NA\"))", "", "Supported / responses with claims"),
    ]
    for row in cmp_rows:
        ws_cmp.append(list(row))
    _style_header(ws_cmp, 5)
    ws_cmp.column_dimensions["A"].width = 30
    ws_cmp.column_dimensions["B"].width = 18
    ws_cmp.column_dimensions["C"].width = 18
    ws_cmp.column_dimensions["D"].width = 16
    ws_cmp.column_dimensions["E"].width = 34

    # 6. Failure Review
    ws_fail = wb.create_sheet("Failure Review")
    fail_headers = ["question_id", "arm", "symptom", "expected", "actual", "evidence", "stage", "hypothesis", "fix", "regression_test"]
    ws_fail.append(fail_headers)
    if failure_review_csv and Path(failure_review_csv).exists():
        with Path(failure_review_csv).open("r", encoding="utf-8-sig", newline="") as f:
            for r_idx, row in enumerate(csv.DictReader(f), start=2):
                for c_idx, h in enumerate(fail_headers, start=1):
                    _set_text_cell(ws_fail, r_idx, c_idx, row.get(h, ""))
    _style_header(ws_fail, len(fail_headers))

    out_path = Path(output_xlsx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return {"output": str(out_path), "status": watermark, "observations": len(observations), "grades": len(grades)}
