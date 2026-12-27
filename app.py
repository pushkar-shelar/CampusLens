"""CampusLens AI — Offline Academic Document Assistant & Evaluation Workspace."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import openpyxl
import psutil
import pymupdf as fitz
import streamlit as st

from campuslens.answer import RuntimeConfig, answer, check_ollama_ready
from campuslens.config import enforce_offline_env, load_config, resolve_project_path
from campuslens.index import IndexError as CampusIndexError
from campuslens.index import LoadedIndex, load_index, load_local_encoder

enforce_offline_env()

st.set_page_config(
    page_title="CampusLens AI — Offline Syllabus Assistant",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.1rem; padding-bottom: 1.5rem; max-width: 1320px; }
    .edition-banner {
        background: #f4f6f8; border-left: 4px solid #1f4e78;
        padding: 0.7rem 0.95rem; border-radius: 4px; margin-bottom: 0.8rem;
        color: #111827; font-size: 0.92rem; line-height: 1.45;
    }
    .quote-box {
        background: #fefce8; border: 1px solid #fde047; border-radius: 4px;
        padding: 0.6rem 0.8rem; margin-top: 0.4rem; margin-bottom: 0.6rem;
        color: #111827; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.84rem; white-space: pre-wrap;
    }
    button:focus-visible, input:focus-visible, textarea:focus-visible {
        outline: 3px solid #1d4ed8 !important; outline-offset: 2px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def _get_cached_index(index_dir_str: str, manifest_mtime: float) -> LoadedIndex:
    return load_index(index_dir_str)


@st.cache_resource(show_spinner=False)
def _get_cached_encoder(model_path_str: str, local_only: bool) -> Any:
    return load_local_encoder(model_path_str, local_only=local_only)


def _find_highlight_rects(page: fitz.Page, quote: str) -> list[fitz.Rect]:
    """Locate verbatim quote or key table values on a PDF page for visual highlighting."""
    rects = page.search_for(quote)
    if rects:
        return rects
    # For structured table_row strings like 'Course Code: PECE10 | Credits: 3', search value fragments
    fragments: list[str] = []
    for part in quote.split("|"):
        val = part.split(":", 1)[-1].strip() if ":" in part else part.strip()
        if len(val) >= 4 and val not in ("-", "√"):
            fragments.append(val)
    if not fragments:
        # Fallback: longest alphanumeric phrase
        words = [w for w in re.split(r"\s+", quote) if len(w) >= 4]
        if words:
            fragments.append(" ".join(words[:5]))
    for frag in fragments[:4]:
        rects.extend(page.search_for(frag))
    return rects


@st.cache_data(max_entries=24, show_spinner=False)
def _render_pdf_page(
    pdf_path_str: str,
    doc_id: str,
    pdf_page: int,
    highlight_quote: str = "",
) -> tuple[bytes, str, int]:
    """Render a 1-based PDF page locally to PNG with optional evidence highlights and plain text."""
    doc = fitz.open(pdf_path_str)
    try:
        if pdf_page < 1 or pdf_page > doc.page_count:
            raise ValueError(f"Page {pdf_page} out of range 1..{doc.page_count}")
        page = doc[pdf_page - 1]
        highlight_count = 0
        if highlight_quote.strip():
            rects = _find_highlight_rects(page, highlight_quote.strip())
            for r in rects:
                annot = page.add_highlight_annot(r)
                annot.set_colors(stroke=(1.0, 0.92, 0.23))
                annot.update()
                highlight_count += 1
        pix = page.get_pixmap(dpi=150)
        img_bytes = pix.tobytes("png")
        plain_text = page.get_text("text")
        return img_bytes, plain_text, highlight_count
    finally:
        doc.close()


def _current_process_rss_mib() -> float:
    """Measure current Python + Ollama RSS in MiB (1,048,576 bytes/MiB)."""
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


def _init_state() -> None:
    defaults = {
        "question_input": "",
        "active_question": "",
        "active_result": None,
        "selected_citation_idx": 0,
        "is_working": False,
        "arm": "B",
        "rss_mib": 0.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _clear_session() -> None:
    st.session_state["question_input"] = ""
    st.session_state["active_question"] = ""
    st.session_state["active_result"] = None
    st.session_state["selected_citation_idx"] = 0
    st.session_state["is_working"] = False


def _render_dashboard_tab() -> None:
    """Render evaluation & university scoring summary from exported workbooks."""
    st.subheader("Evaluation & University Pilot Dashboard")
    eval_path = resolve_project_path("release/evaluation.xlsx")
    uni_path = resolve_project_path("release/universities.xlsx")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Retrieval Evaluation (`evaluation.xlsx`)")
        if eval_path.exists():
            wb = openpyxl.load_workbook(eval_path, data_only=True)
            if "Read Me" in wb.sheetnames:
                rows = [[c.value for c in row] for row in wb["Read Me"].iter_rows(max_row=6)]
                st.table(rows)
            if "Comparison" in wb.sheetnames:
                cmp_rows = [[c.value for c in row] for row in wb["Comparison"].iter_rows()]
                st.dataframe(cmp_rows, use_container_width=True)
        else:
            st.info("No `release/evaluation.xlsx` exported yet. Run `python -m campuslens evaluate` and `report` after authoring the 25 questions.")

    with c2:
        st.markdown("#### University Pilot Ranking (`universities.xlsx`)")
        if uni_path.exists():
            wb = openpyxl.load_workbook(uni_path, data_only=True)
            if "Method" in wb.sheetnames:
                status_val = wb["Method"]["B2"].value
                st.caption(f"Workbook Status: **{status_val}**")
            if "Rankings" in wb.sheetnames:
                rank_rows = [[c.value for c in row] for row in wb["Rankings"].iter_rows(max_row=26)]
                if len(rank_rows) > 1:
                    st.dataframe(rank_rows, use_container_width=True)
                else:
                    st.info("University evidence ledger is currently in DRAFT (coverage < 80% threshold).")
        else:
            st.info("No `release/universities.xlsx` exported yet. Run `python -m campuslens universities`.")


def main() -> None:
    _init_state()
    cfg = load_config()
    pdf_path = resolve_project_path("assets/source.pdf")
    index_dir = resolve_project_path("data/index")
    model_dir = resolve_project_path("assets/models/all-MiniLM-L6-v2")

    st.title("CampusLens AI")
    tab_ask, tab_dash = st.tabs(["Ask about this syllabus", "Evaluation & University Dashboard"])

    with tab_dash:
        _render_dashboard_tab()

    with tab_ask:
        # 1. Starting / Readiness validation (no automatic online fetch)
        missing_items: list[tuple[str, str]] = []
        if not pdf_path.exists():
            missing_items.append(("Syllabus PDF missing (`assets/source.pdf`)", 'Place PDF at assets/source.pdf and run: python -m campuslens ingest --pdf "assets/source.pdf"'))

        index_obj: LoadedIndex | None = None
        manifest_file = index_dir / "index_manifest.json"
        if not manifest_file.exists():
            missing_items.append(("Document index missing (`data/index`)", 'python -m campuslens ingest --pdf "assets/source.pdf"'))
        else:
            try:
                index_obj = _get_cached_index(str(index_dir), manifest_file.stat().st_mtime)
            except CampusIndexError as exc:
                missing_items.append((f"Corrupt or stale index: {exc}", 'python -m campuslens ingest --pdf "assets/source.pdf"'))

        if not model_dir.exists():
            missing_items.append(("Local encoder missing (`assets/models/all-MiniLM-L6-v2`)", ".\\setup.ps1"))

        ok_ollama, ollama_msg, _ = check_ollama_ready(cfg["generator"]["model"], timeout_s=2.0)
        if not ok_ollama:
            missing_items.append((f"Local model unavailable: {ollama_msg}", f"ollama pull {cfg['generator']['model']} (with OLLAMA_NO_CLOUD=1)"))

        if missing_items:
            st.error("Local setup incomplete. Offline mode never fetches assets automatically.")
            for desc, cmd in missing_items:
                st.markdown(f"- **{desc}** — Repair: `{cmd}`")
            st.stop()

        assert index_obj is not None
        src = index_obj.source_manifest
        st.markdown(
            f"""
            <div class="edition-banner">
                <strong>{src.get('title', 'Syllabus')}</strong> &bull;
                {src.get('university', '')} &bull; Scheme: {src.get('scheme', '')} &bull;
                Edition: {src.get('edition', '')} &bull; <strong>{src.get('pages', 0)} PDF pages</strong>
                ({index_obj.manifest.get('chunk_count', 0)} indexed chunks)<br/>
                <span>Notice: Verify critical academic rules against the cited syllabus page.</span><br/>
                <span><strong>Status:</strong> Local model ready (<code>{cfg['generator']['model']}</code>, offline loopback) &bull;
                <strong>Doc SHA-256:</strong> <code>{src.get('doc_id', '')[:12]}...</code></span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2. Question form
        col_q, col_arm = st.columns([5, 1])
        with col_arm:
            st.session_state["arm"] = st.selectbox(
                "Retrieval mode",
                options=["B", "A"],
                format_func=lambda x: "B • Hybrid (Dense + BM25)" if x == "B" else "A • Dense only",
                index=0 if st.session_state["arm"] == "B" else 1,
            )

        with st.form("ask_form", clear_on_submit=False):
            q_text = st.text_input(
                "Question (include semester or course code, e.g., 'What are the credits and marks for PECE10?')",
                key="question_input",
                placeholder="Ask a self-contained question about courses, credits, prerequisites, or assessment...",
            )
            c_ask, c_clear, _ = st.columns([1, 1, 6])
            submitted = c_ask.form_submit_button("Ask", type="primary", disabled=st.session_state["is_working"])
            cleared = c_clear.form_submit_button("Clear", on_click=_clear_session)

        if cleared:
            st.rerun()

        if submitted:
            trimmed = (q_text or "").strip()
            if not trimmed:
                st.warning("Please enter a self-contained question.")
            else:
                st.session_state["is_working"] = True
                st.session_state["active_question"] = trimmed
                status_box = st.empty()
                status_box.info("Finding pages...")
                encoder = _get_cached_encoder(str(model_dir), bool(cfg["encoder"]["local_only"]))
                runtime = RuntimeConfig(
                    model=cfg["generator"]["model"],
                    url=cfg["generator"]["url"],
                    temperature=cfg["generator"]["options"]["temperature"],
                    seed=cfg["generator"]["options"]["seed"],
                    num_ctx=cfg["generator"]["options"]["num_ctx"],
                    num_predict=cfg["generator"]["options"]["num_predict"],
                    deadline_s=cfg["generator"]["deadline_s"],
                    candidate_depth=cfg["retrieval"]["candidate_depth"],
                    context_limit=cfg["retrieval"]["context_limit"],
                    rrf_k=cfg["retrieval"]["rrf_k"],
                    max_query_tokens=cfg["encoder"]["max_tokens"],
                    encoder=encoder,
                )
                status_box.info("Checking the answer...")
                res = answer(trimmed, st.session_state["arm"], index_obj, runtime)
                st.session_state["active_result"] = res.to_dict()
                st.session_state["selected_citation_idx"] = 0
                st.session_state["rss_mib"] = _current_process_rss_mib()
                st.session_state["is_working"] = False
                status_box.empty()

        # 3. Render active result
        res_dict = st.session_state.get("active_result")
        if not res_dict:
            return

        st.caption(f"Question: {st.session_state.get('active_question', '')}")
        ans_col, ev_col = st.columns([3, 2], gap="large")

        with ans_col:
            status = res_dict["status"]
            if status == "answered":
                st.subheader("Answer")
                citations = res_dict.get("citations", [])
                for claim in res_dict.get("claims", []):
                    st.markdown(f"- {claim['text']}")
                    ref_cols = st.columns(max(1, len(claim.get("refs", []))))
                    for r_i, ref in enumerate(claim.get("refs", [])):
                        btn_label = f"PDF Page {ref['pdf_page']} ({ref['id']})"
                        match_idx = next(
                            (i for i, c in enumerate(citations) if c["chunk_id"] == ref["chunk_id"] and c["quote"] == ref["quote"]),
                            0,
                        )
                        if ref_cols[r_i].button(btn_label, key=f"cite_{claim['text'][:16]}_{r_i}_{ref['pdf_page']}"):
                            st.session_state["selected_citation_idx"] = match_idx
                if res_dict.get("warning"):
                    st.warning(f"Validation note: {res_dict['warning']}")

            elif status == "insufficient":
                st.info("I couldn't verify that in this syllabus. Try narrowing your query with a specific course code or semester.")
                if res_dict.get("warning"):
                    st.caption(f"Note: {res_dict['warning']}")

            elif status == "clarify":
                st.info(f"Clarification needed: {res_dict.get('clarification', 'Please specify the course code or semester.')}")

            else:
                code = res_dict.get("error_code", "ERROR")
                st.error(f"Operational error ({code}): {res_dict.get('warning', 'Request failed.')} Your question is preserved above to retry.")

            rss_val = st.session_state.get("rss_mib", 0.0)
            st.caption(f"Elapsed time: {res_dict.get('duration_ms', 0):.0f} ms  |  Combined RSS (Python + Ollama): {rss_val:.1f} MiB")
            with st.expander("Diagnostic details"):
                st.json(
                    {
                        "request_id": res_dict.get("request_id"),
                        "arm": st.session_state.get("arm"),
                        "retrieved_ids": res_dict.get("retrieved_ids", []),
                        "included_ids": res_dict.get("included_ids", []),
                        "dropped_ids": res_dict.get("dropped_ids", []),
                        "model_stop_reason": res_dict.get("model_stop_reason", ""),
                    }
                )

        with ev_col:
            st.subheader("Source Evidence")
            citations = res_dict.get("citations", [])
            if status == "answered" and citations:
                sel_idx = min(st.session_state.get("selected_citation_idx", 0), len(citations) - 1)
                if len(citations) > 1:
                    sel_idx = st.radio(
                        "Select citation",
                        options=list(range(len(citations))),
                        index=sel_idx,
                        format_func=lambda i: f"{citations[i]['id']} — PDF Page {citations[i]['pdf_page']}",
                        horizontal=True,
                    )
                    st.session_state["selected_citation_idx"] = sel_idx

                active_cite = citations[sel_idx]
                page_num = int(active_cite["pdf_page"])
                st.markdown(f"**Quoted passage ({active_cite['id']}, PDF Page {page_num}):**")
                st.markdown(f"<div class='quote-box'>{active_cite['quote']}</div>", unsafe_allow_html=True)

                try:
                    img_bytes, plain_text, hl_count = _render_pdf_page(
                        str(pdf_path), src["doc_id"], page_num, active_cite["quote"]
                    )
                    cap = f"PDF Page {page_num}" + (f" ({hl_count} evidence highlight(s))" if hl_count else "")
                    st.image(img_bytes, caption=cap, use_container_width=True)
                    with st.expander("Selectable page text"):
                        st.text(plain_text)
                except Exception as exc:
                    st.error(f"Could not render PDF page {page_num}: {exc}")
            elif status == "insufficient":
                st.caption("No supporting page references are shown for an unverified query.")
            else:
                st.caption("Select a cited page button after asking a question to inspect the original PDF page.")


if __name__ == "__main__":
    main()
