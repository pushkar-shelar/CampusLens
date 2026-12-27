"""CampusLens AI — Offline Academic Document Assistant & Evaluation Workspace (Gradio UI)."""

from __future__ import annotations

import json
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

_CUSTOM_CSS = """
.gradio-container { max-width: 1340px !important; margin: 0 auto !important; }
.cl-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #f8fafc; padding: 14px 20px; border-radius: 10px;
    margin-bottom: 10px; border: 1px solid #334155;
}
.cl-header h1 { margin: 0 0 4px 0; font-size: 1.45rem; font-weight: 700; color: #ffffff; }
.cl-header p { margin: 0; font-size: 0.9rem; color: #cbd5e1; }
.cl-pill-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
.cl-pill {
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600; background: #1e293b;
    color: #e2e8f0; border: 1px solid #475569;
}
.cl-pill-ok { background: #064e3b; color: #d1fae5; border-color: #10b981; }
.cl-pill-warn { background: #78350f; color: #fef3c7; border-color: #f59e0b; }
.cl-banner {
    background: #f8fafc; border-left: 4px solid #1e3a5f; border-radius: 6px;
    padding: 10px 14px; color: #0f172a; font-size: 0.9rem; margin-bottom: 8px;
}
.cl-badge-ok {
    display: inline-block; padding: 2px 10px; border-radius: 6px; font-weight: 700;
    font-size: 0.82rem; background: #dcfce7; color: #166534; border: 1px solid #86efac;
}
.cl-badge-refuse {
    display: inline-block; padding: 2px 10px; border-radius: 6px; font-weight: 700;
    font-size: 0.82rem; background: #fef9c3; color: #854d0e; border: 1px solid #fde047;
}
.cl-badge-err {
    display: inline-block; padding: 2px 10px; border-radius: 6px; font-weight: 700;
    font-size: 0.82rem; background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5;
}
.cl-metrics {
    display: flex; flex-wrap: wrap; gap: 12px; padding: 8px 12px;
    background: #f1f5f9; border-radius: 8px; border: 1px solid #cbd5e1;
    font-size: 0.85rem; color: #0f172a; margin-top: 6px;
}
button:focus-visible, input:focus-visible, textarea:focus-visible {
    outline: 3px solid #2563eb !important; outline-offset: 2px !important;
}
"""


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


def _format_header_html(cfg: dict[str, Any]) -> str:
    idx, _, missing = _get_index_and_encoder(cfg)
    if missing:
        items = "".join(f"<li><strong>{d}</strong> — Repair: <code>{c}</code></li>" for d, c in missing)
        return (
            "<div class='cl-header'>"
            "<h1>CampusLens AI</h1>"
            "<p>Offline, Citation-Grounded Academic Syllabus Assistant</p>"
            "<div class='cl-pill-row'><span class='cl-pill cl-pill-warn'>Setup Incomplete</span></div>"
            f"</div><div class='cl-banner'><ul>{items}</ul></div>"
        )
    assert idx is not None
    src = idx.source_manifest
    return (
        "<div class='cl-header'>"
        "<h1>CampusLens AI</h1>"
        "<p>Offline, Citation-Grounded Academic Syllabus Assistant &bull; Zero Cloud Calls</p>"
        "<div class='cl-pill-row'>"
        f"<span class='cl-pill cl-pill-ok'>Local Model Ready: {cfg['generator']['model']} (127.0.0.1:11434)</span>"
        f"<span class='cl-pill'>Encoder: all-MiniLM-L6-v2 (Local)</span>"
        f"<span class='cl-pill'>{src.get('pages', 0)} PDF Pages &bull; {idx.manifest.get('chunk_count', 0)} Chunks</span>"
        f"<span class='cl-pill'>Doc SHA-256: {src.get('doc_id', '')[:12]}...</span>"
        "</div>"
        "</div>"
        "<div class='cl-banner'>"
        f"<strong>{src.get('title', 'Syllabus')}</strong> &mdash; "
        f"{src.get('university', '')} &bull; Scheme: <strong>{src.get('scheme', '')}</strong> &bull; "
        f"Academic Year: <strong>{src.get('edition', '')}</strong> &bull; "
        "<em>Verify critical academic rules against the highlighted PDF page.</em>"
        "</div>"
    )


def _load_dashboard_tables() -> tuple[str, list[list[Any]], str, list[list[Any]], str]:
    eval_path = resolve_project_path("release/evaluation.xlsx")
    uni_path = resolve_project_path("release/universities.xlsx")
    dev35_path = resolve_project_path("diagnostics/eval_35_results.json")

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

    dev_summary = "No development benchmark trace found."
    if dev35_path.exists():
        try:
            d35 = json.loads(dev35_path.read_text(encoding="utf-8"))
            rows = d35.get("results", [])
            ans_able = [r for r in rows if r.get("category") in ("easy", "hard")]
            hits = sum(1 for r in ans_able if r.get("expected_page_in_included"))
            answered = sum(1 for r in ans_able if r.get("status") == "answered")
            abs_rows = [r for r in rows if r.get("category") == "absent"]
            refused = sum(1 for r in abs_rows if r.get("status") == "insufficient")
            max_ram = max((r.get("peak_rss_mib", 0.0) for r in rows), default=0.0)
            dev_summary = (
                f"**35-Question Dev Benchmark (`CampusLens_35_Key.json`):** "
                f"Retrieval Recall `{hits}/{len(ans_able)}` ({100*hits/max(1,len(ans_able)):.1f}%) | "
                f"Answered `{answered}/{len(ans_able)}` | Absent Refused `{refused}/{len(abs_rows)}` | "
                f"Peak Combined RSS `{max_ram:.1f} MiB`"
            )
        except Exception:
            pass

    return eval_status, eval_rows, uni_status, uni_rows, dev_summary


def on_ask(question: str, arm_label: str) -> tuple[Any, ...]:
    """Run local retrieval + inference and return UI state without caching answers."""
    cfg = load_config()
    trimmed = (question or "").strip()
    if not trimmed:
        return (
            "<span class='cl-badge-refuse'>Input Required</span>\n\nPlease enter a self-contained question.",
            gr.update(choices=[], value=None, visible=False),
            "",
            None,
            "",
            "",
            {},
            None,
        )

    idx, enc, missing = _get_index_and_encoder(cfg)
    if missing or idx is None or enc is None:
        msg = "<span class='cl-badge-err'>Setup Incomplete</span>\n\n" + "\n".join(f"- {d} (`{c}`)" for d, c in missing)
        return msg, gr.update(choices=[], value=None, visible=False), "", None, "", "", {}, None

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
        deadline_s=cfg["generator"].get("deadline_s", 180),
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
    metrics_html = (
        "<div class='cl-metrics'>"
        f"<span><strong>Response Time:</strong> {res.duration_ms:.0f} ms ({res.duration_ms/1000:.2f} s)</span>"
        f"<span><strong>Combined RAM (Python + Ollama):</strong> {rss_mib:.1f} MiB</span>"
        f"<span><strong>Free System RAM:</strong> {hw.available_ram_mib:.0f} MiB</span>"
        f"<span><strong>Mode:</strong> Arm {arm} ({'Hybrid Dense+BM25' if arm == 'B' else 'Dense'})</span>"
        "</div>"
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
        lines = [
            "<span class='cl-badge-ok'>Verified Answer</span>\n",
            f"**Question:** {trimmed}\n",
        ]
        for c in res.claims:
            refs_str = ", ".join(f"PDF Page {r['pdf_page']} ({r['id']})" for r in c.get("refs", []))
            lines.append(f"- {c['text']}  **[{refs_str}]**")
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
        quote_md = f"**Verbatim Quote ({first_cite['id']}, PDF Page {first_cite['pdf_page']} &bull; {hl_count} highlight(s)):**\n```\n{first_cite['quote']}\n```"
        return (
            "\n".join(lines),
            gr.update(choices=choices, value=choices[0], visible=len(choices) > 0),
            quote_md,
            img,
            plain_txt,
            metrics_html,
            diag,
            res.to_dict(),
        )

    if res.status == "insufficient":
        badge = "<span class='cl-badge-refuse'>Insufficient Evidence (Refused)</span>"
        if res.error_code == "VALIDATION_SUPPRESSED":
            msg = f"{badge}\n\n**Question:** {trimmed}\n\nA candidate answer was suppressed because its citation could not be verified verbatim (`{res.warning}`). Try including a specific course code or semester."
        else:
            msg = f"{badge}\n\n**Question:** {trimmed}\n\nI couldn't verify that in this syllabus. Try narrowing your query with a specific course code or semester."
        return msg, gr.update(choices=[], value=None, visible=False), "No supporting page references shown for an unverified query.", None, "", metrics_html, diag, res.to_dict()

    if res.status == "clarify":
        msg = f"<span class='cl-badge-refuse'>Clarification Needed</span>\n\n**Question:** {trimmed}\n\n{res.clarification}"
        return msg, gr.update(choices=[], value=None, visible=False), "", None, "", metrics_html, diag, res.to_dict()

    err_msg = f"<span class='cl-badge-err'>Operational Error ({res.error_code})</span>\n\n**Question:** {trimmed}\n\n{res.warning}\n\n*Your question is preserved above to retry.*"
    return err_msg, gr.update(choices=[], value=None, visible=False), "", None, "", metrics_html, diag, res.to_dict()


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
    quote_md = f"**Verbatim Quote ({cite['id']}, PDF Page {cite['pdf_page']} &bull; {hl_count} highlight(s)):**\n```\n{cite['quote']}\n```"
    return quote_md, img, plain_txt


def on_clear() -> tuple[Any, ...]:
    """Reset visible session history and evidence inspector."""
    return "", "", gr.update(choices=[], value=None, visible=False), "", None, "", "", {}, None


def build_app() -> gr.Blocks:
    cfg = load_config()
    with gr.Blocks(title="CampusLens AI — Offline Syllabus Assistant") as demo:
        gr.HTML(_format_header_html(cfg))
        stored_result = gr.State(value=None)

        with gr.Tabs():
            with gr.Tab("Syllabus Assistant"):
                with gr.Row():
                    q_box = gr.Textbox(
                        label="Ask a self-contained question (Press Enter to submit)",
                        placeholder="e.g., What is the total credit load shown for Semester VI?",
                        scale=5,
                        lines=1,
                    )
                    arm_dd = gr.Dropdown(
                        label="Retrieval Mode",
                        choices=["B • Hybrid (Dense + BM25)", "A • Dense only"],
                        value="B • Hybrid (Dense + BM25)",
                        scale=2,
                    )

                with gr.Row():
                    ask_btn = gr.Button("Ask", variant="primary", scale=2)
                    cancel_btn = gr.Button("Cancel", scale=1)
                    clear_btn = gr.Button("Clear", scale=1)

                gr.Examples(
                    examples=[
                        ["How much credit does one hour of practical work per week earn?"],
                        ["What is the total credit load shown for Semester VI?"],
                        ["Compare Project-1 (Synopsis) and Project 2 (final) credits and marks."],
                        ["What monthly stipend in rupees does VIT guarantee for OJT01?"],
                    ],
                    inputs=[q_box],
                    label="Pitch Demo Quick Questions (Click to fill, then press Ask)",
                )

                with gr.Row(equal_height=False):
                    with gr.Column(scale=6):
                        ans_md = gr.Markdown("Enter a question above and click **Ask** to get a citation-grounded answer.")
                        metrics_html = gr.HTML("")
                        with gr.Accordion("Developer Trace & Grounding Details", open=False):
                            diag_json = gr.JSON(label="Pipeline Trace")

                    with gr.Column(scale=5):
                        gr.Markdown("### Source Evidence & Page Inspector")
                        cite_radio = gr.Radio(label="Cited Pages (click to switch without re-running model)", choices=[], visible=False)
                        quote_md = gr.Markdown("")
                        pdf_img = gr.Image(label="Highlighted PDF Page", type="pil", height=540)
                        with gr.Accordion("Selectable Page Text", open=False):
                            page_txt = gr.Textbox(label="Extracted Page Text", lines=10, interactive=False)

                ask_inputs = [q_box, arm_dd]
                ask_outputs = [ans_md, cite_radio, quote_md, pdf_img, page_txt, metrics_html, diag_json, stored_result]
                ask_btn.click(fn=on_ask, inputs=ask_inputs, outputs=ask_outputs)
                q_box.submit(fn=on_ask, inputs=ask_inputs, outputs=ask_outputs)
                cancel_btn.click(fn=lambda: _CANCEL_EVENT.set(), inputs=[], outputs=[])
                cite_radio.change(fn=on_select_citation, inputs=[cite_radio, stored_result], outputs=[quote_md, pdf_img, page_txt])
                clear_btn.click(
                    fn=on_clear,
                    inputs=[],
                    outputs=[q_box, ans_md, cite_radio, quote_md, pdf_img, page_txt, metrics_html, diag_json, stored_result],
                )

            with gr.Tab("Evaluation & University Dashboard"):
                refresh_btn = gr.Button("Refresh Workbooks & Benchmarks")
                dev_summary_md = gr.Markdown("")
                eval_status_md = gr.Markdown("")
                eval_df = gr.Dataframe(label="Retrieval Comparison (A Dense vs B Hybrid)", interactive=False)
                uni_status_md = gr.Markdown("")
                uni_df = gr.Dataframe(label="University Pilot Rankings", interactive=False)

                def _refresh_dash() -> tuple[str, list[list[Any]], str, list[list[Any]], str]:
                    return _load_dashboard_tables()

                refresh_btn.click(
                    fn=_refresh_dash,
                    inputs=[],
                    outputs=[eval_status_md, eval_df, uni_status_md, uni_df, dev_summary_md],
                )
                demo.load(
                    fn=_refresh_dash,
                    inputs=[],
                    outputs=[eval_status_md, eval_df, uni_status_md, uni_df, dev_summary_md],
                )

    return demo


if __name__ == "__main__":
    app = build_app()
    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")
    app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False, theme=theme, css=_CUSTOM_CSS)
