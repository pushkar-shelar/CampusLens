"""CampusLens AI — Offline Single-PDF Syllabus Assistant (Streamlit UI)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import fitz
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

# Responsive layout & accessible focus styling for 1366x768 and <=768px viewports
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 1.5rem; max-width: 1280px; }
    .edition-banner {
        background: #f4f6f8; border-left: 4px solid #1f4e78;
        padding: 0.65rem 0.9rem; border-radius: 4px; margin-bottom: 0.75rem;
        color: #111827; font-size: 0.92rem;
    }
    .quote-box {
        background: #f9fafb; border: 1px solid #d1d5db; border-radius: 4px;
        padding: 0.6rem 0.8rem; margin-top: 0.4rem; color: #111827;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85rem;
        white-space: pre-wrap;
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


@st.cache_data(max_entries=24, show_spinner=False)
def _render_pdf_page(pdf_path_str: str, doc_id: str, pdf_page: int) -> tuple[bytes, str]:
    """Render a 1-based PDF page locally to PNG bytes and extract plain selectable text."""
    doc = fitz.open(pdf_path_str)
    try:
        if pdf_page < 1 or pdf_page > doc.page_count:
            raise ValueError(f"Page {pdf_page} out of range 1..{doc.page_count}")
        page = doc[pdf_page - 1]
        pix = page.get_pixmap(dpi=144)
        img_bytes = pix.tobytes("png")
        plain_text = page.get_text("text")
        return img_bytes, plain_text
    finally:
        doc.close()


def _init_state() -> None:
    defaults = {
        "question_input": "",
        "active_question": "",
        "active_result": None,
        "selected_citation_idx": 0,
        "is_working": False,
        "arm": "B",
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


def main() -> None:
    _init_state()
    cfg = load_config()
    pdf_path = resolve_project_path("assets/source.pdf")
    index_dir = resolve_project_path("data/index")
    model_dir = resolve_project_path("assets/models/all-MiniLM-L6-v2")

    st.title("Ask about this syllabus")

    # 1. Starting / Readiness check (no automatic online fetch)
    missing_items: list[tuple[str, str]] = []
    if not pdf_path.exists():
        missing_items.append(("Syllabus PDF missing (`assets/source.pdf`)", "Place PDF at assets/source.pdf and run: python -m campuslens ingest --pdf \"assets/source.pdf\""))

    index_obj: LoadedIndex | None = None
    manifest_file = index_dir / "index_manifest.json"
    if not manifest_file.exists():
        missing_items.append(("Document index missing (`data/index`)", "python -m campuslens ingest --pdf \"assets/source.pdf\""))
    else:
        try:
            index_obj = _get_cached_index(str(index_dir), manifest_file.stat().st_mtime)
        except CampusIndexError as exc:
            missing_items.append((f"Corrupt or stale index: {exc}", "python -m campuslens ingest --pdf \"assets/source.pdf\""))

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
            Edition: {src.get('edition', '')} &bull; <strong>{src.get('pages', 0)} PDF pages</strong><br/>
            <span>Notice: The selected syllabus edition may be historical. Verify critical rules against the cited page.</span><br/>
            <span><strong>Status:</strong> Local model ready (<code>{cfg['generator']['model']}</code>, offline)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Question form (Enter submits, Shift+Enter newline via text_input or form)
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
            "Question (include semester or course code, e.g., 'What are the credits for PCC-CS301?')",
            key="question_input",
            placeholder="Ask a self-contained question about courses, credits, or exam schemes...",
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
            st.session_state["is_working"] = False
            status_box.empty()

    # 3. Render active result (wide answer area left, narrower evidence panel right)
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
                    # Find matching citation index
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

        st.caption(f"Elapsed time: {res_dict.get('duration_ms', 0):.0f} ms")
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
                img_bytes, plain_text = _render_pdf_page(str(pdf_path), src["doc_id"], page_num)
                st.image(img_bytes, caption=f"PDF Page {page_num}", use_container_width=True)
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
