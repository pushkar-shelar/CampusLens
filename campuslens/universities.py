"""University eligibility validation, evidence scoring, sensitivity analysis, and workbook export."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

FEATURES = ["AI", "ENG", "RES", "INF", "IND", "ENR", "INN", "FIT"]


class UniversityValidationError(ValueError):
    """Raised when university eligibility, evidence, or weight configuration is invalid."""


@dataclass
class ScoredInstitution:
    institution_id: str
    legal_name: str
    state: str
    campus: str
    ratings: dict[str, int | None]
    coverage: float
    points: float
    lower_bound: float
    upper_bound: float
    score: float | None
    eligible_for_ranking: bool
    rank: int | None = None


def validate_weights(weights: dict[str, int | float]) -> None:
    """Ensure weights cover all 8 features and sum to 100."""
    if set(weights.keys()) != set(FEATURES):
        raise UniversityValidationError(f"Weights must contain exact features {FEATURES}, got {list(weights.keys())}")
    total = sum(weights.values())
    if abs(total - 100) > 1e-6:
        raise UniversityValidationError(f"Weights must sum to 100, got {total}")


def score_institution_row(
    institution_id: str,
    legal_name: str,
    state: str,
    campus: str,
    ratings: dict[str, int | None],
    weights: dict[str, int | float],
    min_coverage: float = 80.0,
) -> ScoredInstitution:
    """Compute coverage C, points P, bounds [P, P+100-C], and normalized score 100*P/C."""
    validate_weights(weights)
    c_sum = 0.0
    p_sum = 0.0
    for feat in FEATURES:
        r = ratings.get(feat)
        if r is None:
            continue
        if not (0 <= r <= 5):
            raise UniversityValidationError(f"{institution_id} {feat}: rating {r} out of range 0..5.")
        w = float(weights[feat])
        c_sum += w
        p_sum += w * (float(r) / 5.0)

    eligible = c_sum >= min_coverage and c_sum > 0
    norm_score = (100.0 * p_sum / c_sum) if eligible else None
    return ScoredInstitution(
        institution_id=institution_id,
        legal_name=legal_name,
        state=state,
        campus=campus,
        ratings=dict(ratings),
        coverage=c_sum,
        points=p_sum,
        lower_bound=p_sum,
        upper_bound=p_sum + (100.0 - c_sum),
        score=norm_score,
        eligible_for_ranking=eligible,
    )


def rank_institutions(rows: list[ScoredInstitution]) -> list[ScoredInstitution]:
    """Sort eligible institutions by unrounded score desc, coverage desc, FIT desc (missing last), legal_name asc."""
    ranked = [r for r in rows if r.eligible_for_ranking and r.score is not None]
    ranked.sort(
        key=lambda r: (
            -r.score,  # type: ignore[operator]
            -r.coverage,
            -(r.ratings.get("FIT") if r.ratings.get("FIT") is not None else -1),
            r.legal_name.lower(),
        )
    )
    for idx, r in enumerate(ranked, start=1):
        r.rank = idx
    return ranked


def load_university_inputs(
    input_dir: str | Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load institutions.csv, evidence.csv, and recommendations.csv with strict validation."""
    base = Path(input_dir)
    inst_path = base / "institutions.csv"
    ev_path = base / "evidence.csv"
    rec_path = base / "recommendations.csv"

    for p in (inst_path, ev_path):
        if not p.exists():
            raise UniversityValidationError(f"Missing required university input file: {p}")

    with inst_path.open("r", encoding="utf-8-sig", newline="") as f:
        institutions = list(csv.DictReader(f))
    with ev_path.open("r", encoding="utf-8-sig", newline="") as f:
        evidence = list(csv.DictReader(f))

    recommendations: list[dict[str, Any]] = []
    if rec_path.exists():
        with rec_path.open("r", encoding="utf-8-sig", newline="") as f:
            recommendations = list(csv.DictReader(f))

    return institutions, evidence, recommendations


def evaluate_university_pool(
    input_dir: str | Path,
    weights: dict[str, int | float],
    sensitivity_weights: dict[str, int | float],
    min_coverage: float = 80.0,
) -> dict[str, Any]:
    """Validate eligibility & evidence and compute baseline + sensitivity rankings."""
    validate_weights(weights)
    validate_weights(sensitivity_weights)
    institutions, evidence, recommendations = load_university_inputs(input_dir)

    seen_ids: set[str] = set()
    seen_names: set[tuple[str, str, str]] = set()
    eligible_insts: dict[str, dict[str, Any]] = {}

    for row in institutions:
        iid = (row.get("institution_id") or "").strip()
        name = (row.get("legal_name") or "").strip()
        state = (row.get("state") or "").strip()
        campus = (row.get("campus") or "").strip()
        elig = (row.get("eligibility") or "").strip().lower()

        if not iid:
            continue
        if iid in seen_ids:
            raise UniversityValidationError(f"Duplicate institution_id: {iid}")
        seen_ids.add(iid)

        if not name:
            continue  # Blank template slot
        name_key = (name.lower(), state.lower(), campus.lower())
        if name_key in seen_names:
            raise UniversityValidationError(f"Duplicate institution identity: {name_key}")
        seen_names.add(name_key)

        if elig in ("eligible", "verified"):
            eligible_insts[iid] = row

    # Aggregate verified feature ratings (distinguishing verified 0 from blank missing)
    ratings_map: dict[str, dict[str, int | None]] = {
        iid: {f: None for f in FEATURES} for iid in eligible_insts
    }
    for ev in evidence:
        iid = (ev.get("institution_id") or "").strip()
        feat = (ev.get("feature") or "").strip().upper()
        rating_raw = (ev.get("rating") or "").strip()
        status = (ev.get("verification_status") or "").strip().lower()
        src_url = (ev.get("source_url") or "").strip()
        summary = (ev.get("evidence_summary") or "").strip()

        if iid not in eligible_insts or feat not in FEATURES:
            continue
        if rating_raw == "":
            continue
        if status != "verified" or not src_url or not summary:
            # Unverified or source-less rating cannot be counted as verified numeric rating
            continue
        val = int(rating_raw)
        if not (0 <= val <= 5):
            raise UniversityValidationError(f"{iid} {feat}: invalid rating {val}")
        existing = ratings_map[iid][feat]
        if existing is not None and existing != val:
            raise UniversityValidationError(
                f"{iid} {feat}: conflicting verified ratings ({existing} vs {val})."
            )
        ratings_map[iid][feat] = val

    baseline_all: list[ScoredInstitution] = []
    sens_all: list[ScoredInstitution] = []
    for iid, inst in eligible_insts.items():
        r = ratings_map[iid]
        baseline_all.append(
            score_institution_row(
                iid, inst["legal_name"].strip(), inst.get("state", "").strip(), inst.get("campus", "").strip(), r, weights, min_coverage
            )
        )
        sens_all.append(
            score_institution_row(
                iid, inst["legal_name"].strip(), inst.get("state", "").strip(), inst.get("campus", "").strip(), r, sensitivity_weights, min_coverage
            )
        )

    baseline_ranked = rank_institutions(baseline_all)
    sens_ranked = rank_institutions(sens_all)

    return {
        "eligible_count": len(eligible_insts),
        "ranked_count": len(baseline_ranked),
        "baseline_ranked": baseline_ranked,
        "baseline_all": baseline_all,
        "sensitivity_ranked": sens_ranked,
        "evidence": evidence,
        "recommendations": recommendations,
        "weights": weights,
        "sensitivity_weights": sensitivity_weights,
        "min_coverage": min_coverage,
    }


def _style_header(ws: Any, col_count: int) -> None:
    fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    font = Font(bold=True, color="FFFFFF")
    for c in range(1, col_count + 1):
        cell = ws.cell(row=1, column=c)
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(col_count)}1"


def export_university_workbook(
    *,
    input_dir: str | Path,
    output_xlsx: str | Path,
    weights: dict[str, int | float],
    sensitivity_weights: dict[str, int | float],
    min_coverage: float = 80.0,
    is_fixture: bool = False,
) -> dict[str, Any]:
    """Export universities.xlsx with Method, Evidence, Rankings, Top Five, and Sensitivity tabs."""
    res = evaluate_university_pool(input_dir, weights, sensitivity_weights, min_coverage=min_coverage)
    baseline_ranked: list[ScoredInstitution] = res["baseline_ranked"]
    sens_ranked: list[ScoredInstitution] = res["sensitivity_ranked"]
    evidence: list[dict[str, Any]] = res["evidence"]
    recommendations: list[dict[str, Any]] = res["recommendations"]

    is_final = (len(baseline_ranked) >= 25) and (len(recommendations) >= 5) and not is_fixture
    watermark = "FIXTURE" if is_fixture else ("FINAL" if is_final else "DRAFT")

    wb = openpyxl.Workbook()

    # 1. Method
    ws_method = wb.active
    ws_method.title = "Method"
    ws_method.append(["Section", "Detail"])
    method_rows = [
        ("Status", watermark),
        ("Eligibility", "UGC-listed Indian private universities; legal name, state, campus, and UGC URL verified."),
        ("Missing Values", "Unverified or missing evidence stays blank and is never replaced with zero."),
        ("Coverage Rule", f"C = sum of weights with verified ratings; minimum coverage C >= {min_coverage} required for ranking."),
        ("Score & Bounds", "P = sum(weight * rating / 5); Normalized Score = 100 * P / C; Bounds = [P, P + 100 - C]."),
        ("Tie-Breaking", "Unrounded Score desc -> Coverage C desc -> FIT rating desc (missing last) -> Legal Name asc."),
        ("Baseline Weights", ", ".join(f"{k}:{weights[k]}" for k in FEATURES)),
        ("Sensitivity Weights", ", ".join(f"{k}:{sensitivity_weights[k]}" for k in FEATURES)),
        ("Known Biases", "Public disclosure completeness and institutional scale can favour larger, well-documented campuses."),
    ]
    for k, v in method_rows:
        ws_method.append([k, v])
    _style_header(ws_method, 2)
    ws_method.column_dimensions["A"].width = 24
    ws_method.column_dimensions["B"].width = 96

    # 2. Evidence
    ws_ev = wb.create_sheet("Evidence")
    ev_cols = [
        "institution_id", "feature", "observed_value", "rating", "source_url",
        "location", "period", "accessed_on", "evidence_summary", "reviewer", "verification_status",
    ]
    ws_ev.append(ev_cols)
    for row in evidence:
        if not any((row.get(c) or "").strip() for c in ("observed_value", "rating", "source_url", "evidence_summary")):
            continue
        vals = []
        for c in ev_cols:
            v = (row.get(c) or "").strip()
            if c == "rating" and v != "":
                vals.append(int(v))
            else:
                vals.append(v)
        ws_ev.append(vals)
    _style_header(ws_ev, len(ev_cols))

    # 3. Rankings (formula-driven)
    ws_rank = wb.create_sheet("Rankings")
    rank_cols = [
        "Rank", "ID", "Legal Name", "State", "Campus",
        *FEATURES,
        "Coverage (C)", "Lower Bound (P)", "Upper Bound", "Score",
    ]
    ws_rank.append(rank_cols)
    # Put weight row at bottom or use inline constants from weights dict so formulas are self-contained
    for idx, inst in enumerate(baseline_ranked, start=2):
        ws_rank.cell(row=idx, column=1, value=inst.rank)
        ws_rank.cell(row=idx, column=2, value=inst.institution_id)
        ws_rank.cell(row=idx, column=3, value=inst.legal_name)
        ws_rank.cell(row=idx, column=4, value=inst.state)
        ws_rank.cell(row=idx, column=5, value=inst.campus)
        for f_idx, feat in enumerate(FEATURES, start=6):
            ws_rank.cell(row=idx, column=f_idx, value=inst.ratings.get(feat))

        # Coverage C formula: SUMPRODUCT of ISNUMBER(F{r}:M{r}) * weights
        cov_terms = [f"IF(ISNUMBER({get_column_letter(6+i)}{idx}),{weights[f]},0)" for i, f in enumerate(FEATURES)]
        p_terms = [f"IF(ISNUMBER({get_column_letter(6+i)}{idx}),{weights[f]}*{get_column_letter(6+i)}{idx}/5,0)" for i, f in enumerate(FEATURES)]

        ws_rank.cell(row=idx, column=14, value=f"={'+'.join(cov_terms)}")
        ws_rank.cell(row=idx, column=15, value=f"={'+'.join(p_terms)}")
        ws_rank.cell(row=idx, column=16, value=f"=O{idx}+100-N{idx}")
        ws_rank.cell(row=idx, column=17, value=f'=IF(N{idx}>={min_coverage},100*O{idx}/N{idx},"INCOMPLETE")')
        ws_rank.cell(row=idx, column=17).number_format = "0.00"
        ws_rank.cell(row=idx, column=15).number_format = "0.00"
        ws_rank.cell(row=idx, column=16).number_format = "0.00"
    _style_header(ws_rank, len(rank_cols))
    ws_rank.column_dimensions["C"].width = 38

    # 4. Top Five
    ws_top = wb.create_sheet("Top Five")
    top_cols = ["Rank", "ID", "Legal Name", "Score", "Strengths", "Constraint / Risk", "Proposed Department", "Pilot Metric", "Comparison ID", "Rationale"]
    ws_top.append(top_cols)
    rec_by_id = {(r.get("institution_id") or "").strip(): r for r in recommendations}
    for inst in baseline_ranked[:5]:
        rec = rec_by_id.get(inst.institution_id, {})
        ws_top.append([
            inst.rank,
            inst.institution_id,
            inst.legal_name,
            round(inst.score or 0.0, 2),
            rec.get("strengths", ""),
            rec.get("risk", ""),
            rec.get("department", ""),
            rec.get("pilot_metric", ""),
            rec.get("comparison_id", ""),
            rec.get("rationale", ""),
        ])
    _style_header(ws_top, len(top_cols))
    ws_top.column_dimensions["C"].width = 34
    ws_top.column_dimensions["E"].width = 34
    ws_top.column_dimensions["J"].width = 38

    # 5. Sensitivity
    ws_sens = wb.create_sheet("Sensitivity")
    sens_cols = ["Sens Rank", "Baseline Rank", "Rank Change", "ID", "Legal Name", "Coverage", "Baseline Score", "Sensitivity Score"]
    ws_sens.append(sens_cols)
    base_by_id = {r.institution_id: r for r in baseline_ranked}
    for s_inst in sens_ranked:
        b_inst = base_by_id.get(s_inst.institution_id)
        b_rank = b_inst.rank if b_inst else None
        b_score = round(b_inst.score, 2) if (b_inst and b_inst.score is not None) else None
        s_score = round(s_inst.score, 2) if s_inst.score is not None else None
        change = (b_rank - s_inst.rank) if (b_rank is not None and s_inst.rank is not None) else ""
        ws_sens.append([
            s_inst.rank,
            b_rank,
            change,
            s_inst.institution_id,
            s_inst.legal_name,
            s_inst.coverage,
            b_score,
            s_score,
        ])
    _style_header(ws_sens, len(sens_cols))
    ws_sens.column_dimensions["E"].width = 38

    out_path = Path(output_xlsx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return {
        "output": str(out_path),
        "status": watermark,
        "eligible_count": res["eligible_count"],
        "ranked_count": res["ranked_count"],
    }
