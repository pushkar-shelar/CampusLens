"""CampusLens AI — Offline Academic Document Assistant & Evaluation Server (FastAPI + HTML/CSS/JS)."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import openpyxl
import psutil
import pymupdf as fitz
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from campuslens.answer import RuntimeConfig, answer, check_ollama_ready
from campuslens.config import enforce_offline_env, load_config, resolve_project_path
from campuslens.index import IndexError as CampusIndexError
from campuslens.index import LoadedIndex, load_index, load_local_encoder
from campuslens.resources import AdaptivePageCache, get_hardware_profile

enforce_offline_env()

_CACHED_INDEX: LoadedIndex | None = None
_CACHED_ENCODER: Any | None = None
_PAGE_CACHE = AdaptivePageCache(max_ram_fraction=0.04)
_CANCEL_EVENT = threading.Event()


def _get_index_and_encoder(cfg: dict[str, Any]) -> tuple[LoadedIndex | None, Any | None, list[dict[str, str]]]:
    global _CACHED_INDEX, _CACHED_ENCODER
    pdf_path = resolve_project_path("assets/source.pdf")
    index_dir = resolve_project_path("data/index")
    model_dir = resolve_project_path("assets/models/all-MiniLM-L6-v2")
    missing: list[dict[str, str]] = []

    if not pdf_path.exists():
        missing.append({"desc": "Syllabus PDF missing (assets/source.pdf)", "cmd": 'python -m campuslens ingest --pdf "assets/source.pdf"'})

    manifest_file = index_dir / "index_manifest.json"
    if not manifest_file.exists():
        missing.append({"desc": "Document index missing (data/index)", "cmd": 'python -m campuslens ingest --pdf "assets/source.pdf"'})
    else:
        try:
            if _CACHED_INDEX is None:
                _CACHED_INDEX = load_index(index_dir)
        except CampusIndexError as exc:
            missing.append({"desc": f"Corrupt or stale index: {exc}", "cmd": 'python -m campuslens ingest --pdf "assets/source.pdf"'})

    if not model_dir.exists():
        missing.append({"desc": "Local encoder missing (assets/models/all-MiniLM-L6-v2)", "cmd": ".\\setup.ps1"})
    elif _CACHED_ENCODER is None and not missing:
        _CACHED_ENCODER = load_local_encoder(str(model_dir), local_only=bool(cfg["encoder"]["local_only"]))

    ok_ollama, ollama_msg, _ = check_ollama_ready(cfg["generator"]["model"], timeout_s=2.0)
    if not ok_ollama:
        missing.append({"desc": f"Local model unavailable: {ollama_msg}", "cmd": f"ollama pull {cfg['generator']['model']}"})

    return _CACHED_INDEX, _CACHED_ENCODER, missing


def _find_highlight_rects(page: fitz.Page, quote: str) -> list[fitz.Rect]:
    rects = page.search_for(quote)
    if rects:
        return rects
    fragments: list[str] = []
    for part in quote.split("|"):
        val = part.split(":", 1)[-1].strip() if ":" in part else part.strip()
        if len(val) >= 4 and val not in ("-", "√"):
            fragments.append(val)
    if not fragments:
        words = [w for w in re.split(r"\s+", quote) if len(w) >= 4]
        if words:
            fragments.append(" ".join(words[:5]))
    for frag in fragments[:4]:
        rects.extend(page.search_for(frag))
    return rects


def _render_pdf_page_b64(pdf_path: Path, doc_id: str, pdf_page: int, quote: str = "") -> tuple[str, str, int]:
    key = (doc_id, pdf_page, quote.strip())
    cached = _PAGE_CACHE.get(key)
    if cached is not None:
        return cached

    doc = fitz.open(str(pdf_path))
    try:
        if pdf_page < 1 or pdf_page > doc.page_count:
            raise ValueError(f"Page {pdf_page} out of range 1..{doc.page_count}")
        page = doc[pdf_page - 1]
        hl_count = 0
        if quote.strip():
            for r in _find_highlight_rects(page, quote.strip()):
                annot = page.add_highlight_annot(r)
                annot.set_colors(stroke=(1.0, 0.92, 0.23))
                annot.update()
                hl_count += 1
        pix = page.get_pixmap(dpi=150)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        plain_text = page.get_text("text")
    finally:
        doc.close()

    res = (b64, plain_text, hl_count)
    _PAGE_CACHE.put(key, res)
    return res


def _current_process_rss_mib() -> float:
    total = 0
    seen: set[int] = set()
    try:
        me = psutil.Process()
        seen.add(me.pid)
        total += me.memory_info().rss
        for c in me.children(recursive=True):
            if c.pid not in seen:
                seen.add(c.pid)
                total += c.memory_info().rss
    except Exception:
        pass
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if "ollama" in name and proc.info["pid"] not in seen:
                seen.add(proc.info["pid"])
                total += psutil.Process(proc.info["pid"]).memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return round(total / 1_048_576, 1)


class AskRequest(BaseModel):
    question: str
    arm: str = "B"


def create_app() -> FastAPI:
    app = FastAPI(title="CampusLens AI", version="1.0.0")
    web_dir = resolve_project_path("web")
    app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(str(web_dir / "index.html"))

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        cfg = load_config()
        idx, _, missing = _get_index_and_encoder(cfg)
        hw = get_hardware_profile()
        return {
            "ready": len(missing) == 0,
            "missing": missing,
            "model": cfg["generator"]["model"],
            "source": idx.source_manifest if idx else None,
            "chunks": idx.manifest.get("chunk_count", 0) if idx else 0,
            "rss_mib": _current_process_rss_mib(),
            "hardware": {
                "available_ram_mib": hw.available_ram_mib,
                "total_ram_mib": hw.total_ram_mib,
                "cpu_cores_logical": hw.cpu_cores_logical,
            },
        }

    @app.post("/api/ask")
    def api_ask(req: AskRequest) -> dict[str, Any]:
        cfg = load_config()
        idx, enc, missing = _get_index_and_encoder(cfg)
        if missing or idx is None or enc is None:
            raise HTTPException(status_code=503, detail="Local setup incomplete.")
        _CANCEL_EVENT.clear()
        arm = "B" if req.arm.strip().upper() == "B" else "A"
        runtime = RuntimeConfig(
            model=cfg["generator"]["model"],
            url=cfg["generator"]["url"],
            temperature=cfg["generator"]["options"]["temperature"],
            seed=cfg["generator"]["options"]["seed"],
            num_ctx=cfg["generator"]["options"].get("num_ctx"),
            num_predict=cfg["generator"]["options"]["num_predict"],
            stall_timeout_s=cfg["generator"].get("stall_timeout_s", 45),
            deadline_s=cfg["generator"].get("deadline_s", 180),
            candidate_depth=cfg["retrieval"].get("candidate_depth"),
            context_limit=cfg["retrieval"].get("context_limit"),
            rrf_k=cfg["retrieval"]["rrf_k"],
            max_query_tokens=cfg["encoder"]["max_tokens"],
            encoder=enc,
            cancel_event=_CANCEL_EVENT,
        )
        res = answer(req.question, arm, idx, runtime)
        payload = res.to_dict()
        payload["rss_mib"] = _current_process_rss_mib()
        return payload

    @app.post("/api/cancel")
    def api_cancel() -> dict[str, bool]:
        _CANCEL_EVENT.set()
        return {"cancelled": True}

    @app.get("/api/page/{pdf_page}")
    def api_page(pdf_page: int, quote: str = Query(default="")) -> dict[str, Any]:
        cfg = load_config()
        idx, _, _ = _get_index_and_encoder(cfg)
        doc_id = idx.source_manifest["doc_id"] if idx else "local"
        try:
            b64, plain_text, hl_count = _render_pdf_page_b64(
                resolve_project_path("assets/source.pdf"), doc_id, pdf_page, quote
            )
            return {"image_base64": b64, "plain_text": plain_text, "highlight_count": hl_count}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/dashboard")
    def api_dashboard() -> dict[str, Any]:
        eval_path = resolve_project_path("release/evaluation.xlsx")
        uni_path = resolve_project_path("release/universities.xlsx")
        dev35_path = resolve_project_path("diagnostics/eval_35_results.json")

        eval_status = "Pending (run evaluate & report)"
        eval_rows: list[list[Any]] = []
        if eval_path.exists():
            wb = openpyxl.load_workbook(eval_path, data_only=True)
            eval_status = str(wb["Read Me"]["B2"].value) if "Read Me" in wb.sheetnames else "OK"
            if "Comparison" in wb.sheetnames:
                eval_rows = [[c.value for c in row] for row in wb["Comparison"].iter_rows()]

        uni_status = "Pending"
        uni_rows: list[list[Any]] = []
        if uni_path.exists():
            wb = openpyxl.load_workbook(uni_path, data_only=True)
            uni_status = str(wb["Method"]["B2"].value) if "Method" in wb.sheetnames else "OK"
            if "Rankings" in wb.sheetnames:
                uni_rows = [[c.value for c in row] for row in wb["Rankings"].iter_rows(max_row=26)]

        dev35: dict[str, Any] = {}
        if dev35_path.exists():
            try:
                d35 = json.loads(dev35_path.read_text(encoding="utf-8"))
                rows = d35.get("results", [])
                ans_able = [r for r in rows if r.get("category") in ("easy", "hard")]
                hits = sum(1 for r in ans_able if r.get("expected_page_in_included"))
                abs_rows = [r for r in rows if r.get("category") == "absent"]
                refused = sum(1 for r in abs_rows if r.get("status") == "insufficient")
                dev35 = {
                    "hits": hits,
                    "answerable": len(ans_able),
                    "recall_pct": round(100 * hits / max(1, len(ans_able)), 1),
                    "absent_refused": refused,
                    "absent_total": len(abs_rows),
                    "peak_rss_mib": max((r.get("peak_rss_mib", 0.0) for r in rows), default=0.0),
                }
            except Exception:
                pass

        return {
            "eval_status": eval_status,
            "eval_rows": eval_rows,
            "uni_status": uni_status,
            "uni_rows": uni_rows,
            "dev35": dev35,
        }

    return app


app = create_app()

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="info")
