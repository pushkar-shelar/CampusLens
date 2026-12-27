"""Benchmark validation, isolated A/B pair execution, 100ms RSS sampling, and blind review export."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import platform
import random
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from campuslens.answer import AnswerResult, RuntimeConfig, SYSTEM_PROMPT, answer, check_ollama_ready
from campuslens.index import LoadedIndex


class BenchmarkValidationError(ValueError):
    """Raised when questions.csv, grades.csv, or run manifest fails validation."""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_questions_csv(
    csv_path: str | Path,
    *,
    expected_doc_sha256: str | None = None,
    max_pages: int | None = None,
    expected_counts: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Validate inputs/questions.csv (25 rows: 10 easy, 10 hard, 5 absent) and return (rows, file_sha256)."""
    path = Path(csv_path)
    if not path.exists():
        raise BenchmarkValidationError(f"Questions file not found: {path}")

    raw_bytes = path.read_bytes()
    file_hash = _sha256_bytes(raw_bytes)

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required_cols = {
            "question_id",
            "category",
            "question",
            "expected_answer",
            "required_facts",
            "evidence_groups",
            "absence_check",
            "doc_sha256",
        }
        if not reader.fieldnames or not required_cols.issubset(set(reader.fieldnames)):
            raise BenchmarkValidationError(
                f"Missing required columns in {path}. Expected: {sorted(required_cols)}"
            )
        rows = list(reader)

    if len(rows) != 25:
        raise BenchmarkValidationError(f"Expected exactly 25 questions, found {len(rows)}.")

    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    cat_counts: dict[str, int] = {"easy": 0, "hard": 0, "absent": 0}

    for row in rows:
        qid = (row.get("question_id") or "").strip()
        cat = (row.get("category") or "").strip().lower()
        qtext = (row.get("question") or "").strip()
        exp = (row.get("expected_answer") or "").strip()
        req_facts = (row.get("required_facts") or "").strip()
        ev_raw = (row.get("evidence_groups") or "").strip()
        abs_check = (row.get("absence_check") or "").strip()
        doc_sha = (row.get("doc_sha256") or "").strip()

        if not qid or qid in seen_ids:
            raise BenchmarkValidationError(f"Missing or duplicate question_id: {qid!r}")
        seen_ids.add(qid)

        if cat not in cat_counts:
            raise BenchmarkValidationError(f"{qid}: invalid category {cat!r}")
        cat_counts[cat] += 1

        if not qtext:
            raise BenchmarkValidationError(f"{qid}: empty question text.")
        norm_q = " ".join(qtext.lower().split())
        if norm_q in seen_prompts:
            raise BenchmarkValidationError(f"{qid}: duplicate question prompt.")
        seen_prompts.add(norm_q)

        if not exp:
            raise BenchmarkValidationError(f"{qid}: missing expected_answer.")
        if cat in ("easy", "hard") and not req_facts:
            raise BenchmarkValidationError(f"{qid}: missing required_facts for answerable question.")
        if cat == "absent" and not abs_check:
            raise BenchmarkValidationError(f"{qid}: missing absence_check explanation for absent question.")

        if expected_doc_sha256 and doc_sha and doc_sha != expected_doc_sha256:
            raise BenchmarkValidationError(
                f"{qid}: doc_sha256 mismatch ({doc_sha} != {expected_doc_sha256})."
            )
        if expected_doc_sha256 and not doc_sha:
            raise BenchmarkValidationError(f"{qid}: missing doc_sha256.")

        try:
            groups = json.loads(ev_raw) if ev_raw else []
        except json.JSONDecodeError as exc:
            raise BenchmarkValidationError(f"{qid}: malformed evidence_groups JSON: {exc}") from exc

        if not isinstance(groups, list):
            raise BenchmarkValidationError(f"{qid}: evidence_groups must be a JSON array.")
        if cat == "absent" and groups != []:
            raise BenchmarkValidationError(f"{qid}: absent question must have empty evidence_groups [].")
        if cat in ("easy", "hard") and not groups:
            raise BenchmarkValidationError(f"{qid}: answerable question must have non-empty evidence_groups.")

        for grp in groups:
            if not isinstance(grp, list) or not grp:
                raise BenchmarkValidationError(f"{qid}: each evidence group must be a non-empty list of pages.")
            for p in grp:
                if not isinstance(p, int) or p < 1 or (max_pages is not None and p > max_pages):
                    raise BenchmarkValidationError(f"{qid}: invalid page number {p!r} in evidence_groups.")

        row["_parsed_groups"] = groups

    exp_counts = expected_counts or {"easy": 10, "hard": 10, "absent": 5}
    if cat_counts != exp_counts:
        raise BenchmarkValidationError(
            f"Category counts {cat_counts} do not match required {exp_counts}."
        )

    return rows, file_hash


class RssSampler:
    """Samples app process + children + local Ollama processes every sample_ms."""

    def __init__(self, sample_ms: int = 100) -> None:
        self.sample_s = max(0.02, sample_ms / 1000.0)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_rss_bytes: int = 0
        self.idle_rss_bytes: int = 0
        self.scope: str = "unmeasured"

    @staticmethod
    def _collect_pids() -> tuple[set[int], bool]:
        pids: set[int] = set()
        ollama_found = False
        try:
            me = psutil.Process()
            pids.add(me.pid)
            for child in me.children(recursive=True):
                pids.add(child.pid)
        except Exception:
            pass

        for proc in psutil.process_iter(["pid", "name"]):
            try:
                name = (proc.info.get("name") or "").lower()
                if "ollama" in name:
                    pids.add(proc.info["pid"])
                    ollama_found = True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return pids, ollama_found

    def sample_once(self) -> tuple[int, str]:
        pids, ollama_found = self._collect_pids()
        total = 0
        for pid in pids:
            try:
                total += psutil.Process(pid).memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        scope = "app_children_plus_ollama" if ollama_found else "app_children_only"
        return total, scope

    def _run(self) -> None:
        while not self._stop.is_set():
            rss, scope = self.sample_once()
            if rss > self.peak_rss_bytes:
                self.peak_rss_bytes = rss
            if scope == "app_children_plus_ollama":
                self.scope = scope
            elif self.scope == "unmeasured":
                self.scope = scope
            self._stop.wait(self.sample_s)

    def start(self) -> None:
        self.idle_rss_bytes, self.scope = self.sample_once()
        self.peak_rss_bytes = self.idle_rss_bytes
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> tuple[int, int, str]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        rss, scope = self.sample_once()
        if rss > self.peak_rss_bytes:
            self.peak_rss_bytes = rss
        if scope == "app_children_plus_ollama":
            self.scope = scope
        return self.idle_rss_bytes, self.peak_rss_bytes, self.scope


def build_run_manifest(
    *,
    run_id: str,
    questions_hash: str,
    index: LoadedIndex,
    runtime: RuntimeConfig,
    model_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build immutable manifest for a benchmark pair."""
    return {
        "run_id": run_id,
        "questions_sha256": questions_hash,
        "doc_id": index.source_manifest["doc_id"],
        "index_manifest_sha256": _sha256_text(json.dumps(index.manifest, sort_keys=True)),
        "system_prompt_sha256": _sha256_text(SYSTEM_PROMPT),
        "model": runtime.model,
        "model_digest": (model_info or {}).get("digest", "unknown"),
        "runtime_options": {
            "temperature": runtime.temperature,
            "seed": runtime.seed,
            "num_ctx": runtime.num_ctx,
            "num_predict": runtime.num_predict,
            "deadline_s": runtime.deadline_s,
            "candidate_depth": runtime.candidate_depth,
            "context_limit": runtime.context_limit,
            "rrf_k": runtime.rrf_k,
        },
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "machine": platform.machine(),
        },
    }


def _manifest_comparable_subset(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "questions_sha256": m.get("questions_sha256"),
        "doc_id": m.get("doc_id"),
        "index_manifest_sha256": m.get("index_manifest_sha256"),
        "system_prompt_sha256": m.get("system_prompt_sha256"),
        "model": m.get("model"),
        "runtime_options": m.get("runtime_options"),
    }


def run_benchmark_pair(
    *,
    questions_csv: str | Path,
    run_dir: str | Path,
    run_id: str,
    index: LoadedIndex,
    runtime: RuntimeConfig,
    sample_ms: int = 100,
    is_fixture: bool = False,
    expected_counts: dict[str, int] | None = None,
    skip_warmup: bool = False,
) -> dict[str, Any]:
    """Execute or resume an A/B benchmark pair with strict manifest equality and checkpointing."""
    questions, q_hash = validate_questions_csv(
        questions_csv,
        expected_doc_sha256=index.source_manifest["doc_id"],
        max_pages=int(index.source_manifest["pages"]),
        expected_counts=expected_counts,
    )

    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    obs_path = out_dir / "observations.jsonl"

    model_info = None
    if runtime.client is None:
        ok, msg, model_info = check_ollama_ready(runtime.model)
        if not ok:
            raise RuntimeError(f"Ollama readiness check failed: {msg}")

    new_manifest = build_run_manifest(
        run_id=run_id,
        questions_hash=q_hash,
        index=index,
        runtime=runtime,
        model_info=model_info,
    )
    new_manifest["is_fixture"] = is_fixture
    new_manifest["created_on"] = dt.datetime.now(dt.timezone.utc).isoformat()

    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if _manifest_comparable_subset(existing_manifest) != _manifest_comparable_subset(new_manifest):
            raise BenchmarkValidationError(
                "Existing run manifest differs from current settings/questions/prompt. "
                "Create a new run ID instead of overwriting."
            )
    else:
        manifest_path.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")

    # Load existing completed primary observations
    completed: set[tuple[str, str]] = set()
    if obs_path.exists():
        with obs_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    completed.add((rec["question_id"], rec["arm"]))

    # Warm-up query (recorded separately, not in observations.jsonl)
    if not skip_warmup and not completed:
        warmup_res = answer("Warm up query: list semester subjects", "A", index, runtime)
        (out_dir / "warmup.json").write_text(
            json.dumps(
                {
                    "status": warmup_res.status,
                    "duration_ms": warmup_res.duration_ms,
                    "error_code": warmup_res.error_code,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Execute odd: A then B; even: B then A
    for idx, row in enumerate(questions, start=1):
        qid = row["question_id"].strip()
        qtext = row["question"].strip()
        arms = ("A", "B") if idx % 2 == 1 else ("B", "A")
        for order_pos, arm in enumerate(arms, start=1):
            if (qid, arm) in completed:
                continue

            sampler = RssSampler(sample_ms=sample_ms)
            sampler.start()
            res: AnswerResult = answer(qtext, arm, index, runtime)
            idle_rss, peak_rss, scope = sampler.stop()

            pdf_pages = sorted({c["pdf_page"] for c in res.citations})
            record = {
                "run_id": run_id,
                "arm": arm,
                "question_id": qid,
                "category": row["category"].strip().lower(),
                "order": f"{arms[0]}->{arms[1]} (step {order_pos})",
                "question": qtext,
                "ranked_ids": res.retrieved_ids,
                "sent_ids": res.included_ids,
                "dropped_ids": res.dropped_ids,
                "status": res.status,
                "claims": res.claims,
                "quoted_evidence": res.citations,
                "pdf_pages": pdf_pages,
                "clarification": res.clarification,
                "validation_warnings": res.warning,
                "elapsed_ms": res.duration_ms,
                "idle_rss_bytes": idle_rss,
                "peak_rss_bytes": peak_rss,
                "rss_scope": scope,
                "error_code": res.error_code,
                "model_stop_reason": res.model_stop_reason,
                "request_id": res.request_id,
            }
            with obs_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            completed.add((qid, arm))

    return generate_blind_review(out_dir)


def generate_blind_review(run_dir: str | Path, seed: int = 42) -> dict[str, Any]:
    """Produce shuffled blind review CSV (R01..R50) and external mapping."""
    out_dir = Path(run_dir)
    obs_path = out_dir / "observations.jsonl"
    observations: list[dict[str, Any]] = []
    with obs_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                observations.append(json.loads(line))

    rng = random.Random(seed)
    indices = list(range(len(observations)))
    rng.shuffle(indices)

    review_rows: list[dict[str, Any]] = []
    mapping: dict[str, dict[str, str]] = {}
    for i, obs_idx in enumerate(indices, start=1):
        obs = observations[obs_idx]
        rid = f"R{i:02d}"
        mapping[rid] = {
            "question_id": obs["question_id"],
            "arm": obs["arm"],
            "request_id": obs["request_id"],
        }
        answer_text = " | ".join(c["text"] for c in obs.get("claims", []))
        if not answer_text:
            answer_text = obs.get("clarification") or obs.get("status", "")
        review_rows.append(
            {
                "review_id": rid,
                "question_id": obs["question_id"],
                "question": obs["question"],
                "status": obs["status"],
                "answer_text": answer_text,
                "pdf_pages": json.dumps(obs.get("pdf_pages", [])),
                "quoted_evidence": json.dumps(obs.get("quoted_evidence", []), ensure_ascii=False),
            }
        )

    with (out_dir / "review_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)

    with (out_dir / "review_blind.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["review_id", "question_id", "question", "status", "answer_text", "pdf_pages", "quoted_evidence"],
        )
        writer.writeheader()
        writer.writerows(review_rows)

    # Also write a blank grades template matching the review_ids
    with (out_dir / "grades_template.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["review_id", "correct", "unsupported", "citation_ok", "refusal", "notes", "reviewer"],
        )
        writer.writeheader()
        for r in review_rows:
            writer.writerow({"review_id": r["review_id"], "correct": "", "unsupported": "", "citation_ok": "", "refusal": "", "notes": "", "reviewer": ""})

    return {"observations": len(observations), "review_file": str(out_dir / "review_blind.csv")}
