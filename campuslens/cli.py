"""Unified CLI for CampusLens AI (`python -m campuslens <command>`)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Sequence

import psutil

from campuslens.answer import RuntimeConfig, answer, check_ollama_ready
from campuslens.config import enforce_offline_env, load_config, resolve_project_path
from campuslens.index import IndexError as CampusIndexError
from campuslens.index import build_and_save_index, load_index, load_local_encoder
from campuslens.measure import BenchmarkValidationError, run_benchmark_pair
from campuslens.reports import export_evaluation_workbook
from campuslens.source import SourceValidationError, validate_and_extract_pdf
from campuslens.universities import UniversityValidationError, export_university_workbook


def _default_encoder_path(cfg: dict) -> str:
    local_dir = resolve_project_path("assets/models/all-MiniLM-L6-v2")
    if local_dir.exists():
        return str(local_dir)
    return cfg["encoder"]["id"]


def cmd_doctor(args: argparse.Namespace) -> int:
    """Inspect OS, CPU, RAM, Python packages, local encoder, index, and Ollama readiness."""
    enforce_offline_env()
    cfg = load_config()
    issues: list[str] = []

    print(f"OS: {platform.platform()}")
    print(f"Python: {platform.python_version()} ({platform.architecture()[0]})")
    print(f"RAM: {round(psutil.virtual_memory().total / (1024**3), 2)} GiB")

    required_pkgs = [
        "fitz", "numpy", "sentence_transformers", "rank_bm25",
        "requests", "gradio", "psutil", "openpyxl", "pytest", "torch",
    ]
    missing_pkgs = []
    for pkg in required_pkgs:
        try:
            __import__(pkg)
        except ImportError:
            missing_pkgs.append(pkg)
    if missing_pkgs:
        issues.append(f"Missing Python packages: {missing_pkgs}")
        print(f"Packages: MISSING {missing_pkgs}")
    else:
        print("Packages: OK")

    model_dir = resolve_project_path("assets/models/all-MiniLM-L6-v2")
    if model_dir.exists():
        print(f"Local Encoder: OK ({model_dir})")
    else:
        issues.append(f"Local encoder snapshot not found at {model_dir}. Run setup.ps1.")
        print(f"Local Encoder: MISSING ({model_dir})")

    idx_dir = resolve_project_path("data/index")
    try:
        idx = load_index(idx_dir)
        print(f"Index: OK ({idx.manifest['chunk_count']} chunks, doc_id={idx.manifest['doc_id'][:12]}...)")
    except CampusIndexError as exc:
        issues.append(f"Index not ready: {exc}")
        print(f"Index: NOT READY ({exc})")

    ok_ollama, ollama_msg, _ = check_ollama_ready(cfg["generator"]["model"])
    if ok_ollama:
        print(f"Ollama: OK ({ollama_msg})")
    else:
        issues.append(ollama_msg)
        print(f"Ollama: NOT READY ({ollama_msg})")

    if issues:
        print("\nDoctor found issues:")
        for item in issues:
            print(f" - {item}")
        return 1
    print("\nDoctor check PASSED (local-only ready).")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    """Validate PDF, extract pages/tables, and atomically build dense + BM25 index."""
    enforce_offline_env()
    cfg = load_config()
    pdf_path = resolve_project_path(args.pdf)
    index_dir = resolve_project_path(args.index_dir)

    try:
        manifest, pages_data = validate_and_extract_pdf(
            pdf_path,
            title=args.title or "",
            university=args.university or "",
            scheme=args.scheme or "",
            edition=args.edition or "",
            url=args.url or "",
        )
    except SourceValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    enc_path = _default_encoder_path(cfg)
    encoder = load_local_encoder(enc_path, local_only=cfg["encoder"]["local_only"])
    idx_manifest = build_and_save_index(
        index_dir,
        manifest.__dict__,
        pages_data,
        encoder,
        encoder_id=cfg["encoder"]["id"],
        encoder_revision="pinned-local",
        target_tokens=cfg["encoder"]["target_tokens"],
        overlap=cfg["encoder"]["overlap"],
        max_tokens=cfg["encoder"]["max_tokens"],
        normalize=cfg["encoder"]["normalize"],
    )
    print(
        json.dumps(
            {
                "status": "ingested",
                "doc_id": manifest.doc_id,
                "pages": manifest.pages,
                "tables": manifest.total_tables,
                "low_text_pages": manifest.low_text_pages,
                "empty_pages": manifest.empty_pages,
                "chunks": idx_manifest["chunk_count"],
                "index_dir": str(index_dir),
            },
            indent=2,
        )
    )
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    """Ask a single question against the indexed PDF using Arm A (dense) or Arm B (hybrid)."""
    enforce_offline_env()
    cfg = load_config()
    index_dir = resolve_project_path(args.index_dir)

    try:
        idx = load_index(index_dir)
    except CampusIndexError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    encoder = load_local_encoder(_default_encoder_path(cfg), local_only=cfg["encoder"]["local_only"])
    runtime = RuntimeConfig(
        model=cfg["generator"]["model"],
        url=cfg["generator"]["url"],
        temperature=cfg["generator"]["options"]["temperature"],
        seed=cfg["generator"]["options"]["seed"],
        num_ctx=cfg["generator"]["options"].get("num_ctx"),
        num_predict=cfg["generator"]["options"]["num_predict"],
        stall_timeout_s=cfg["generator"].get("stall_timeout_s", 45),
        deadline_s=cfg["generator"].get("deadline_s"),
        candidate_depth=cfg["retrieval"].get("candidate_depth"),
        context_limit=cfg["retrieval"].get("context_limit"),
        rrf_k=cfg["retrieval"]["rrf_k"],
        max_query_tokens=cfg["encoder"]["max_tokens"],
        encoder=encoder,
    )
    res = answer(args.question, args.arm, idx, runtime)
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    return 0 if res.status != "error" else 1


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Run or resume an isolated A/B benchmark pair."""
    enforce_offline_env()
    cfg = load_config()
    index_dir = resolve_project_path(args.index_dir)
    questions_csv = resolve_project_path(args.questions)
    run_dir = resolve_project_path(Path("runs") / args.run)

    try:
        idx = load_index(index_dir)
        encoder = load_local_encoder(_default_encoder_path(cfg), local_only=cfg["encoder"]["local_only"])
        runtime = RuntimeConfig(
            model=cfg["generator"]["model"],
            url=cfg["generator"]["url"],
            temperature=cfg["generator"]["options"]["temperature"],
            seed=cfg["generator"]["options"]["seed"],
            num_ctx=cfg["generator"]["options"].get("num_ctx"),
            num_predict=cfg["generator"]["options"]["num_predict"],
            stall_timeout_s=cfg["generator"].get("stall_timeout_s", 45),
            deadline_s=cfg["generator"].get("deadline_s"),
            candidate_depth=cfg["retrieval"].get("candidate_depth"),
            context_limit=cfg["retrieval"].get("context_limit"),
            rrf_k=cfg["retrieval"]["rrf_k"],
            max_query_tokens=cfg["encoder"]["max_tokens"],
            encoder=encoder,
        )
        summary = run_benchmark_pair(
            questions_csv=questions_csv,
            run_dir=run_dir,
            run_id=args.run,
            index=idx,
            runtime=runtime,
            sample_ms=cfg["evaluation"]["sample_ms"],
            is_fixture=args.fixture,
            expected_counts=cfg["evaluation"]["counts"],
        )
        print(json.dumps(summary, indent=2))
        return 0
    except (CampusIndexError, BenchmarkValidationError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def cmd_report(args: argparse.Namespace) -> int:
    """Export evaluation.xlsx from a run directory and human grades."""
    run_dir = resolve_project_path(Path("runs") / args.run)
    questions_csv = resolve_project_path(args.questions)
    grades_csv = resolve_project_path(args.grades) if args.grades else None
    failure_csv = resolve_project_path(args.failures) if args.failures else None
    output_xlsx = resolve_project_path(args.output)

    try:
        res = export_evaluation_workbook(
            run_dir=run_dir,
            questions_csv=questions_csv,
            grades_csv=grades_csv,
            failure_review_csv=failure_csv,
            output_xlsx=output_xlsx,
            require_final=args.final,
        )
        print(json.dumps(res, indent=2))
        return 0
    except (BenchmarkValidationError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def cmd_universities(args: argparse.Namespace) -> int:
    """Validate university ledger, compute baseline + sensitivity ranks, and export universities.xlsx."""
    cfg = load_config()
    input_dir = resolve_project_path(args.input)
    output_xlsx = resolve_project_path(args.output)

    try:
        res = export_university_workbook(
            input_dir=input_dir,
            output_xlsx=output_xlsx,
            weights=cfg["university"]["weights"],
            sensitivity_weights=cfg["university"]["sensitivity"],
            min_coverage=cfg["university"]["min_coverage"],
            is_fixture=args.fixture,
        )
        print(json.dumps(res, indent=2))
        return 0
    except UniversityValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def cmd_diagnose(args: argparse.Namespace) -> int:
    """Run a single question with full diagnostic trace saved to diagnostics/query_traces/."""
    enforce_offline_env()
    cfg = load_config()
    index_dir = resolve_project_path(args.index_dir)

    try:
        idx = load_index(index_dir)
    except CampusIndexError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    from campuslens.index import tokenize_for_bm25
    from campuslens.measure import RssSampler

    encoder = load_local_encoder(_default_encoder_path(cfg), local_only=cfg["encoder"]["local_only"])
    runtime = RuntimeConfig(
        model=cfg["generator"]["model"],
        url=cfg["generator"]["url"],
        temperature=cfg["generator"]["options"]["temperature"],
        seed=cfg["generator"]["options"]["seed"],
        num_ctx=cfg["generator"]["options"].get("num_ctx"),
        num_predict=cfg["generator"]["options"]["num_predict"],
        stall_timeout_s=cfg["generator"].get("stall_timeout_s", 45),
        deadline_s=cfg["generator"].get("deadline_s"),
        candidate_depth=cfg["retrieval"].get("candidate_depth"),
        context_limit=cfg["retrieval"].get("context_limit"),
        rrf_k=cfg["retrieval"]["rrf_k"],
        max_query_tokens=cfg["encoder"]["max_tokens"],
        encoder=encoder,
    )
    sampler = RssSampler(sample_ms=100)
    sampler.start()
    res = answer(args.question, args.arm, idx, runtime)
    idle_rss, peak_rss, rss_scope = sampler.stop()

    trace = {
        "request_id": res.request_id,
        "question": args.question,
        "query_tokens": tokenize_for_bm25(args.question),
        "arm": args.arm.upper(),
        "status": res.status,
        "claims": res.claims,
        "citations": res.citations,
        "retrieved_ids": res.retrieved_ids,
        "included_ids": res.included_ids,
        "dropped_ids": res.dropped_ids,
        "included_pages": [idx.chunk_by_id[c]["pdf_page"] for c in res.included_ids],
        "resource_allocation": res.resource_allocation,
        "completeness": res.completeness,
        "duration_ms": res.duration_ms,
        "idle_rss_mib": round(idle_rss / 1_048_576, 2),
        "peak_rss_mib": round(peak_rss / 1_048_576, 2),
        "rss_scope": rss_scope,
        "model_stop_reason": res.model_stop_reason,
        "warning": res.warning,
        "error_code": res.error_code,
    }
    trace_dir = resolve_project_path("diagnostics/query_traces")
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_file = trace_dir / f"{res.request_id}.json"
    trace_file.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(trace, indent=2, ensure_ascii=False))
    print(f"\nSaved trace: {trace_file}")
    return 0 if res.status != "error" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m campuslens", description="CampusLens AI CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check local environment, models, index, and Ollama readiness")
    p_doc.set_defaults(func=cmd_doctor)

    p_ing = sub.add_parser("ingest", help="Validate PDF and build dense + BM25 index")
    p_ing.add_argument("--pdf", required=True, help="Path to syllabus PDF")
    p_ing.add_argument("--index-dir", default="data/index", help="Output index directory")
    p_ing.add_argument("--title", default="", help="Document title")
    p_ing.add_argument("--university", default="", help="University or body name")
    p_ing.add_argument("--scheme", default="", help="Curriculum scheme")
    p_ing.add_argument("--edition", default="", help="Edition or academic year")
    p_ing.add_argument("--url", default="", help="Source URL")
    p_ing.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Ask a single question against the indexed syllabus")
    p_ask.add_argument("--question", required=True, help="Question text")
    p_ask.add_argument("--arm", choices=["A", "B", "a", "b"], default="B", help="Retrieval arm (A=dense, B=hybrid)")
    p_ask.add_argument("--index-dir", default="data/index", help="Index directory")
    p_ask.set_defaults(func=cmd_ask)

    p_diag = sub.add_parser("diagnose", help="Run a question and save a full diagnostic trace JSON")
    p_diag.add_argument("--question", required=True, help="Question text")
    p_diag.add_argument("--arm", choices=["A", "B", "a", "b"], default="B", help="Retrieval arm (A=dense, B=hybrid)")
    p_diag.add_argument("--index-dir", default="data/index", help="Index directory")
    p_diag.set_defaults(func=cmd_diagnose)

    p_eval = sub.add_parser("evaluate", help="Run or resume a 25-question A/B benchmark pair")
    p_eval.add_argument("--questions", default="inputs/questions.csv", help="Path to questions.csv")
    p_eval.add_argument("--run", required=True, help="Run ID (stored under runs/<run>)")
    p_eval.add_argument("--index-dir", default="data/index", help="Index directory")
    p_eval.add_argument("--fixture", action="store_true", help="Mark run as FIXTURE")
    p_eval.set_defaults(func=cmd_evaluate)

    p_rep = sub.add_parser("report", help="Export evaluation.xlsx from run observations and grades")
    p_rep.add_argument("--run", required=True, help="Run ID under runs/")
    p_rep.add_argument("--questions", default="inputs/questions.csv", help="Path to questions.csv")
    p_rep.add_argument("--grades", default="inputs/grades.csv", help="Path to grades.csv")
    p_rep.add_argument("--failures", default="inputs/failure_review.csv", help="Path to failure_review.csv")
    p_rep.add_argument("--output", default="release/evaluation.xlsx", help="Output .xlsx path")
    p_rep.add_argument("--final", action="store_true", help="Require 50/50 graded non-fixture run")
    p_rep.set_defaults(func=cmd_report)

    p_uni = sub.add_parser("universities", help="Validate and export university ranking workbook")
    p_uni.add_argument("--input", default="inputs/universities", help="Directory with institutions/evidence/recommendations CSVs")
    p_uni.add_argument("--output", default="release/universities.xlsx", help="Output .xlsx path")
    p_uni.add_argument("--fixture", action="store_true", help="Mark workbook as FIXTURE")
    p_uni.set_defaults(func=cmd_universities)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
