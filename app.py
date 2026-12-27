"""CampusLens AI — Offline Academic Document Assistant & Evaluation Workspace (Gradio UI)."""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any

# Enforce offline & zero-telemetry before importing Gradio/Transformers
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gradio as gr
import openpyxl
import psutil
import pymupdf as fitz
from PIL import Image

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


def _get_index_and_encoder(cfg: dict[str, Any]) -> tuple[LoadedIndex | None, Any | None, list[tuple[str, str]]]:
    """Validate local PDF, index, encoder, and Ollama without any online fetch."""
    global _CACHED_INDEX, _CACHED_ENCODER
    pdf_path = resolve_project_path("assets/source.pdf")
    index_dir = resolve_project_path("data/index")
    model_dir = resolve_project_path("assets/models/all-MiniLM-L6-v2")
    missing: list[tuple[str, str]] = []

    if not pdf_path.exists():
        missing.append(("Syllabus PDF missing (`assets/source.pdf`)", 'python -m campuslens ingest --pdf "assets/source.pdf"'))

    manifest_file = index_dir / "index_manifest.json"
    if not manifest_file.exists():
        missing.append(("Document index missing (`data/index`)", 'python -m campuslens ingest --pdf "assets/source.pdf"'))
    else:
        try:
            if _CACHED_INDEX is None:
                _CACHED_INDEX = load_index(index_dir)
        except CampusIndexError as exc:
            missing.append((f"Corrupt or stale index: {exc}", 'python -m campuslens ingest --pdf "assets/source.pdf"'))

    if not model_dir.exists():
        missing.append(("Local encoder missing (`assets/models/all-MiniLM-L6-v2`)", ".\\setup.ps1"))
    elif _CACHED_ENCODER is None and not missing:
        _CACHED_ENCODER = load_local_encoder(str(model_dir), local_only=bool(cfg["encoder"]["local_only"]))

    ok_ollama, ollama_msg, _ = check_ollama_ready(cfg["generator"]["model"], timeout_s=2.0)
    if not ok_ollama:
        missing.append((f"Local model unavailable: {ollama_msg}", f"ollama pull {cfg['generator']['model']} (with OLLAMA_NO_CLOUD=1)"))

    return _CACHED_INDEX, _CACHED_ENCODER, missing


def _find_highlight_rects(page: fitz.Page, quote: str) -> list[fitz.Rect]:
    """Locate verbatim quote or key table values on a PDF page for visual highlighting."""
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


def _render_pdf_page(pdf_path: Path, doc_id: str, pdf_page: int, quote: str = "") -> tuple[Image.Image, str, int]:
    """Render a 1-based PDF page locally to PIL Image with memory-adaptive LRU cache and highlights."""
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
        plain_text = page.get_text("text")
    finally:
        doc.close()

    res = (img, plain_text, hl_count)
    _PAGE_CACHE.put(key, res)
    return res


def _current_process_rss_mib() -> float:
    """Measure combined Python + Ollama RSS in MiB."""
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


def _format_status_banner(cfg: dict[str, Any]) -> str:
    idx, _, missing = _get_index_and_encoder(cfg)
    if missing:
        lines = ["### Setup Incomplete (Offline mode never fetches assets automatically)"]
        for desc, cmd in missing:
            lines.append(f"- **{desc}** — Repair: `{cmd}`")
        return "\n".join(lines)
    assert idx is not None
    src = idx.source_manifest
    return (
        f"**{src.get('title', 'Syllabus')}** | {src.get('university', '')} | "
        f"Scheme: **{src.get('scheme', '')}** | Edition: **{src.get('edition', '')}** | "
        f"**{src.get('pages', 0)} PDF pages** ({idx.manifest.get('chunk_count', 0)} indexed chunks)\n\n"
        f"**Status:** Local model ready (`{cfg['generator']['model']}`, offline loopback `127.0.0.1:11434`) | "
        f"**Doc SHA-256:** `{src.get('doc_id', '')[:12]}...`\n\n"
        "*Notice: Verify critical academic rules against the cited syllabus page.*"
    )


def _load_dashboard_tables() -> tuple[str, list[list[Any]], str, list[list[Any]]]:
    eval_path = resolve_project_path("release/evaluation.xlsx")
    uni_path = resolve_project_path("release/universities.xlsx")

    eval_status = "No `release/evaluation.xlsx` exported yet. Run `evaluate` and `report` after filling `inputs/questions.csv`."
    eval_rows: list[list[Any]] = []
    if eval_path.exists():
        wb = openpyxl.load_workbook(eval_path, data_only=True)
        if "Comparison" in wb.sheetnames:
            eval_rows = [[c.value for c in row] for row in wb["Comparison"].iter_rows()]
        eval_status = f"Loaded `release/evaluation.xlsx` ({wb['Read Me']['B2'].value if 'Read Me' in wb.sheetnames else 'OK'})"

    uni_status = "No `release/universities.xlsx` exported yet."
    uni_rows: list[list[Any]] = []
    if uni_path.exists():
        wb = openpyxl.load_workbook(uni_path, data_only=True)
        status_val = wb["Method"]["B2"].value if "Method" in wb.sheetnames else "OK"
        uni_status = f"Loaded `release/universities.xlsx` (**{status_val}**)"
        if "Rankings" in wb.sheetnames:
            uni_rows = [[c.value for c in row] for row in wb["Rankings"].iter_rows(max_row=26)]

    return eval_status, eval_rows, uni_status, uni_rows


def on_ask(question: str, arm_label: str) -> tuple[Any, ...]:
    """Run local retrieval + inference and return UI state without caching answers."""
    cfg = load_config()
    trimmed = (question or "").strip()
    if not trimmed:
        return (
            "Please enter a self-contained question.",
            gr.update(choices=[], value=None, visible=False),
            "",
            None,
            "",
            "Elapsed: 0 ms",
            {},
            None,
        )

    idx, enc, missing = _get_index_and_encoder(cfg)
    if missing or idx is None or enc is None:
        msg = "Setup incomplete:\n" + "\n".join(f"- {d} (`{c}`)" for d, c in missing)
        return msg, gr.update(choices=[], value=None, visible=False), "", None, "", "Elapsed: 0 ms", {}, None

    arm = "B" if arm_label.startswith("B") else "A"
    _CANCEL_EVENT.clear()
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
        encoder=enc,
        cancel_event=_CANCEL_EVENT,
    )

    res = answer(trimmed, arm, idx, runtime)
    rss_mib = _current_process_rss_mib()
    hw = get_hardware_profile()
    cache_stats = _PAGE_CACHE.stats()
    metrics_md = (
        f"**Elapsed:** {res.duration_ms:.0f} ms  |  **Combined RSS:** {rss_mib:.1f} MiB  |  "
        f"**Free RAM:** {hw.available_ram_mib:.0f} MiB  |  **Arm:** {arm}"
    )
    diag = {
        "request_id": res.request_id,
        "status": res.status,
        "arm": arm,
        "retrieved_ids": res.retrieved_ids,
        "included_ids": res.included_ids,
        "dropped_ids": res.dropped_ids,
        "model_stop_reason": res.model_stop_reason,
        "error_code": res.error_code,
        "resource_allocation": res.resource_allocation,
        "completeness": res.completeness,
        "page_cache": cache_stats,
    }

    if res.status == "answered":
        lines = [f"**Question:** {trimmed}\n", "### Answer"]
        for c in res.claims:
            refs_str = ", ".join(f"PDF Page {r['pdf_page']} ({r['id']})" for r in c.get("refs", []))
            lines.append(f"- {c['text']}  *[{refs_str}]*")
        if res.warning:
            lines.append(f"\n> **Validation note:** {res.warning}")

        citations = res.citations
        choices = [f"{i+1}. {c['id']} — PDF Page {c['pdf_page']}" for i, c in enumerate(citations)]
        first_cite = citations[0]
        img, plain_txt, hl_count = _render_pdf_page(
            resolve_project_path("assets/source.pdf"),
            idx.source_manifest["doc_id"],
            int(first_cite["pdf_page"]),
            first_cite["quote"],
        )
        quote_md = f"**Quoted passage ({first_cite['id']}, PDF Page {first_cite['pdf_page']} — {hl_count} highlight(s)):**\n```\n{first_cite['quote']}\n```"
        return (
            "\n".join(lines),
            gr.update(choices=choices, value=choices[0], visible=len(choices) > 0),
            quote_md,
            img,
            plain_txt,
            metrics_md,
            diag,
            res.to_dict(),
        )

    if res.status == "insufficient":
        if res.error_code == "VALIDATION_SUPPRESSED":
            msg = f"**Question:** {trimmed}\n\nThe model produced a candidate answer, but its citations could not be verified verbatim against the syllabus (`{res.warning}`). Try a more specific course code or semester."
        else:
            msg = f"**Question:** {trimmed}\n\nI couldn't verify that in this syllabus. Try narrowing your query with a specific course code or semester."
        return msg, gr.update(choices=[], value=None, visible=False), "No supporting page references shown.", None, "", metrics_md, diag, res.to_dict()

    if res.status == "clarify":
        msg = f"**Question:** {trimmed}\n\n**Clarification needed:** {res.clarification}"
        return msg, gr.update(choices=[], value=None, visible=False), "", None, "", metrics_md, diag, res.to_dict()

    err_msg = f"**Question:** {trimmed}\n\n**Operational error (`{res.error_code}`):** {res.warning}\n\n*Your question is preserved above to retry.*"
    return err_msg, gr.update(choices=[], value=None, visible=False), "", None, "", metrics_md, diag, res.to_dict()


def on_select_citation(choice: str | None, stored_result: dict[str, Any] | None) -> tuple[str, Image.Image | None, str]:
    """Switch cited PDF page locally without re-running inference."""
    if not choice or not stored_result:
        return "", None, ""
    citations = stored_result.get("citations", [])
    if not citations:
        return "", None, ""
    try:
        idx_num = int(choice.split(".", 1)[0]) - 1
    except ValueError:
        idx_num = 0
    idx_num = max(0, min(idx_num, len(citations) - 1))
    cite = citations[idx_num]
    idx_obj = _CACHED_INDEX
    doc_id = idx_obj.source_manifest["doc_id"] if idx_obj else "local"
    img, plain_txt, hl_count = _render_pdf_page(
        resolve_project_path("assets/source.pdf"),
        doc_id,
        int(cite["pdf_page"]),
        cite["quote"],
    )
    quote_md = f"**Quoted passage ({cite['id']}, PDF Page {cite['pdf_page']} — {hl_count} highlight(s)):**\n```\n{cite['quote']}\n```"
    return quote_md, img, plain_txt


def on_clear() -> tuple[Any, ...]:
    """Reset visible session history and evidence inspector."""
    return "", "", gr.update(choices=[], value=None, visible=False), "", None, "", "", {}, None


def build_app() -> gr.Blocks:
    cfg = load_config()
    with gr.Blocks(title="CampusLens AI — Offline Syllabus Assistant") as demo:
        gr.Markdown("# CampusLens AI")
        stored_result = gr.State(value=None)

        with gr.Tabs():
            with gr.Tab("Ask about this syllabus"):
                status_md = gr.Markdown(_format_status_banner(cfg))

                with gr.Row():
                    q_box = gr.Textbox(
                        label="Question (include semester or course code, e.g., 'What are the credits and required prerequisite for PECE10?')",
                        placeholder="Ask a self-contained question about courses, credits, prerequisites, or assessment...",
                        scale=5,
                        lines=1,
                    )
                    arm_dd = gr.Dropdown(
                        label="Retrieval mode",
                        choices=["B • Hybrid (Dense + BM25)", "A • Dense only"],
                        value="B • Hybrid (Dense + BM25)",
                        scale=1,
                    )

                with gr.Row():
                    ask_btn = gr.Button("Ask", variant="primary")
                    cancel_btn = gr.Button("Cancel")
                    clear_btn = gr.Button("Clear")

                with gr.Row():
                    with gr.Column(scale=3):
                        ans_md = gr.Markdown(label="Answer")
                        metrics_md = gr.Markdown("")
                        with gr.Accordion("Diagnostic details", open=False):
                            diag_json = gr.JSON(label="Trace & Retrieval IDs")

                    with gr.Column(scale=2):
                        gr.Markdown("### Source Evidence")
                        cite_radio = gr.Radio(label="Select citation", choices=[], visible=False)
                        quote_md = gr.Markdown("")
                        pdf_img = gr.Image(label="Highlighted PDF Page", type="pil")
                        with gr.Accordion("Selectable page text", open=False):
                            page_txt = gr.Textbox(label="Extracted Page Text", lines=12, interactive=False)

                ask_inputs = [q_box, arm_dd]
                ask_outputs = [ans_md, cite_radio, quote_md, pdf_img, page_txt, metrics_md, diag_json, stored_result]
                ask_btn.click(fn=on_ask, inputs=ask_inputs, outputs=ask_outputs)
                q_box.submit(fn=on_ask, inputs=ask_inputs, outputs=ask_outputs)
                cancel_btn.click(fn=lambda: _CANCEL_EVENT.set(), inputs=[], outputs=[])
                cite_radio.change(fn=on_select_citation, inputs=[cite_radio, stored_result], outputs=[quote_md, pdf_img, page_txt])
                clear_btn.click(
                    fn=on_clear,
                    inputs=[],
                    outputs=[q_box, ans_md, cite_radio, quote_md, pdf_img, page_txt, metrics_md, diag_json, stored_result],
                )

            with gr.Tab("Evaluation & University Dashboard"):
                refresh_btn = gr.Button("Refresh Workbooks")
                eval_status_md = gr.Markdown("")
                eval_df = gr.Dataframe(label="Retrieval Comparison (A Dense vs B Hybrid)", interactive=False)
                uni_status_md = gr.Markdown("")
                uni_df = gr.Dataframe(label="University Pilot Rankings", interactive=False)

                def _refresh_dash() -> tuple[str, list[list[Any]], str, list[list[Any]]]:
                    return _load_dashboard_tables()

                refresh_btn.click(fn=_refresh_dash, inputs=[], outputs=[eval_status_md, eval_df, uni_status_md, uni_df])
                demo.load(fn=_refresh_dash, inputs=[], outputs=[eval_status_md, eval_df, uni_status_md, uni_df])

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
