"""PDF validation, document profiling, geometric merged-header table extraction, and source manifest."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pymupdf as fitz

EXTRACTION_VERSION = "2.0.0"
MIN_PAGES = 40
MIN_VISIBLE_CHARS_FLAG = 40
MIN_USABLE_TEXT_PAGES_RATIO = 0.25

_DATA_ROW_HINT_RE = re.compile(
    r"(?:\b[A-Z]{2,6}[-_]?\d{2,5}[A-Z]?\b|^\d{1,3}$|^\d+(?:\.\d+)?$|^√$|^-$|^[IVX]{1,4}$)"
)


class SourceValidationError(ValueError):
    """Raised when a PDF fails validation (corrupt, encrypted, short, or scanned)."""


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_text(text: str) -> str:
    """Normalize Unicode (NFKC) and collapse internal whitespace."""
    normalized = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", normalized).strip()


def _detect_repeated_margin_lines(
    pages_lines: list[list[tuple[str, float, float]]],
    page_heights: list[float],
) -> set[str]:
    """Identify repeated header/footer boilerplate strings appearing across >= 40% of pages."""
    if len(pages_lines) < 5:
        return set()
    margin_counts: Counter[str] = Counter()
    for lines, height in zip(pages_lines, page_heights):
        if height <= 0:
            continue
        seen_on_page: set[str] = set()
        for text, y0, y1 in lines:
            norm = normalize_text(text)
            if not norm or len(norm) > 140:
                continue
            if y1 <= height * 0.10 or y0 >= height * 0.90:
                seen_on_page.add(norm)
        for item in seen_on_page:
            margin_counts[item] += 1
    threshold = max(3, int(len(pages_lines) * 0.4))
    return {text for text, count in margin_counts.items() if count >= threshold}


def _extract_printed_label(page: fitz.Page) -> str | None:
    """Extract PDF's embedded page label if reliable, else None."""
    try:
        label = page.get_label()
        if label and label.strip():
            return label.strip()
    except Exception:
        pass
    return None


def _is_data_row(cells: list[tuple[float, float, str]]) -> bool:
    """Heuristically determine if a table row contains data rather than header labels."""
    if not cells:
        return False
    texts = [t for _, _, t in cells]
    # Header keywords strongly indicate a header row unless a course code/tick is present
    joined = " ".join(texts).lower()
    has_course_code = any(re.search(r"\b[a-z]{2,6}[-_]?\d{2,5}[a-z]?\b", t.lower()) for t in texts)
    has_tick_or_dash = any(t in ("√", "✓", "-") for t in texts)
    if has_tick_or_dash:
        return True
    if has_course_code and "passing" not in joined and "ncrf" not in joined:
        return True
    # Pure numeric first column (e.g. Sr. No. '1', '19') or Roman numeral ('I', 'II', 'V')
    first_txt = texts[0].strip()
    if re.match(r"^(?:\d{1,3}|[IVX]{1,4})$", first_txt) and len(texts) >= 2:
        return True
    return False


def _x_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _extract_tables_from_page(
    page: fitz.Page,
    inherited_header_spec: list[tuple[float, float, str]] | None = None,
) -> tuple[list[dict[str, Any]], list[fitz.Rect], list[tuple[float, float, str]] | None]:
    """
    Extract structured tables with geometric x-interval alignment for multi-row merged headers.
    Returns (tables_out, table_rects, last_header_spec).
    """
    tables_out: list[dict[str, Any]] = []
    table_rects: list[fitz.Rect] = []
    last_header_spec = inherited_header_spec

    try:
        finder = page.find_tables()
    except Exception:
        return tables_out, table_rects, last_header_spec

    for t_idx, tab in enumerate(finder.tables):
        rect = fitz.Rect(tab.bbox)
        # Extract geometric (x0, x1, text) for each non-empty cell per row
        geom_rows: list[list[tuple[float, float, str]]] = []
        for row in tab.rows:
            row_cells: list[tuple[float, float, str]] = []
            for cell_rect in row.cells:
                if cell_rect is None:
                    continue
                txt = normalize_text(page.get_textbox(cell_rect) or "")
                if txt:
                    row_cells.append((float(cell_rect[0]), float(cell_rect[2]), txt))
            if row_cells:
                row_cells.sort(key=lambda c: c[0])
                geom_rows.append(row_cells)

        if not geom_rows:
            continue

        # Partition leading header rows vs data rows
        split_idx = 0
        while split_idx < len(geom_rows) and not _is_data_row(geom_rows[split_idx]):
            split_idx += 1

        if split_idx == 0 and inherited_header_spec:
            # Continuation table without repeated header
            header_rows_geom: list[list[tuple[float, float, str]]] = []
            data_rows_geom = geom_rows
            col_spec = inherited_header_spec
        elif split_idx == 0:
            # Fallback: treat row 0 as header
            header_rows_geom = [geom_rows[0]]
            data_rows_geom = geom_rows[1:]
            col_spec = []
        else:
            header_rows_geom = geom_rows[:split_idx]
            data_rows_geom = geom_rows[split_idx:]
            col_spec = []

        if not data_rows_geom:
            continue

        # Determine canonical leaf column x-intervals from the data rows (most representative row)
        if not col_spec:
            # Pick the data row with the most cells as canonical x-intervals
            template_row = max(data_rows_geom, key=len)
            leaf_intervals = [(c[0], c[1]) for c in template_row]
            # Build composite header name for each leaf interval by x-overlap across header rows
            col_spec = []
            for lx0, lx1 in leaf_intervals:
                parts: list[str] = []
                for hrow in header_rows_geom:
                    # Collect all header cells overlapping this leaf column by > 25% of leaf width
                    leaf_w = max(1.0, lx1 - lx0)
                    matched = [
                        htxt
                        for hx0, hx1, htxt in hrow
                        if _x_overlap(lx0, lx1, hx0, hx1) >= min(4.0, 0.25 * leaf_w)
                    ]
                    if matched:
                        combined = " ".join(matched)
                        if combined not in parts and not any(combined in p for p in parts):
                            parts.append(combined)
                col_name = " > ".join(parts) if parts else f"Col{len(col_spec) + 1}"
                col_spec.append((lx0, lx1, col_name))

        last_header_spec = col_spec
        headers = [name for _, _, name in col_spec]

        aligned_rows: list[list[str]] = []
        for drow in data_rows_geom:
            row_vals = [""] * len(col_spec)
            for dx0, dx1, dtxt in drow:
                # Assign cell to the column(s) with maximum x-overlap
                best_ci = -1
                best_ov = 0.0
                for ci, (cx0, cx1, _) in enumerate(col_spec):
                    ov = _x_overlap(dx0, dx1, cx0, cx1)
                    if ov > best_ov:
                        best_ov = ov
                        best_ci = ci
                if best_ci >= 0:
                    if row_vals[best_ci]:
                        row_vals[best_ci] = f"{row_vals[best_ci]} {dtxt}"
                    else:
                        row_vals[best_ci] = dtxt
            if any(row_vals):
                aligned_rows.append(row_vals)

        if not aligned_rows:
            continue

        table_rects.append(rect)
        tables_out.append(
            {
                "table_index": t_idx,
                "bbox": [round(v, 2) for v in tab.bbox],
                "headers": headers,
                "rows": aligned_rows,
                "raw_rows": [headers] + aligned_rows,
            }
        )

    return tables_out, table_rects, last_header_spec


@dataclass
class SourceManifest:
    doc_id: str
    title: str
    university: str
    scheme: str
    edition: str
    pages: int
    byte_size: int
    url: str
    accessed_on: str
    extraction_version: str
    low_text_pages: list[int]
    empty_pages: list[int]
    total_tables: int


def profile_pdf(pdf_path: str | Path) -> dict[str, Any]:
    """Generate a structural profiling report for a PDF before ingestion."""
    path = Path(pdf_path)
    doc = fitz.open(str(path))
    try:
        empty_pages: list[int] = []
        low_text_pages: list[int] = []
        table_pages: list[int] = []
        total_tables = 0
        course_codes: Counter[str] = Counter()
        for idx, page in enumerate(doc):
            pno = idx + 1
            txt = page.get_text("text") or ""
            vis = len(re.sub(r"\s+", "", txt))
            if vis == 0:
                empty_pages.append(pno)
            elif vis < MIN_VISIBLE_CHARS_FLAG:
                low_text_pages.append(pno)
            for c in re.findall(r"\b[A-Z]{2,6}[-_]?\d{2,5}[A-Z]?\b", txt):
                course_codes[c] += 1
            tabs = page.find_tables()
            if tabs.tables:
                total_tables += len(tabs.tables)
                table_pages.append(pno)
        return {
            "file": str(path),
            "sha256": compute_sha256(path),
            "pages": doc.page_count,
            "encrypted": doc.is_encrypted,
            "empty_pages": empty_pages,
            "low_text_pages": low_text_pages,
            "total_tables": total_tables,
            "table_pages_count": len(table_pages),
            "top_course_codes": course_codes.most_common(15),
        }
    finally:
        doc.close()


def validate_and_extract_pdf(
    pdf_path: str | Path,
    *,
    title: str = "",
    university: str = "",
    scheme: str = "",
    edition: str = "",
    url: str = "",
    accessed_on: str = "",
    min_pages: int = MIN_PAGES,
) -> tuple[SourceManifest, list[dict[str, Any]]]:
    """Validate a PDF and extract page-by-page blocks, aligned tables, and audit warnings."""
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise SourceValidationError(f"PDF file not found: {path}")

    byte_size = path.stat().st_size
    if byte_size == 0:
        raise SourceValidationError(f"PDF file is empty (0 bytes): {path}")

    doc_id = compute_sha256(path)

    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise SourceValidationError(f"Corrupt or unreadable PDF ({path}): {exc}") from exc

    try:
        if doc.is_encrypted:
            raise SourceValidationError(f"Encrypted PDF is not permitted: {path}")
        page_count = doc.page_count
        if page_count < min_pages:
            raise SourceValidationError(
                f"PDF has {page_count} pages; minimum required is {min_pages} pages."
            )

        # First pass: collect margin line candidates for boilerplate detection
        pages_margin_lines: list[list[tuple[str, float, float]]] = []
        page_heights: list[float] = []
        for page in doc:
            rect = page.rect
            page_heights.append(rect.height)
            lines: list[tuple[str, float, float]] = []
            text_dict = page.get_text("dict")
            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans_text = "".join(s.get("text", "") for s in line.get("spans", []))
                    bbox = line.get("bbox", (0, 0, 0, 0))
                    if spans_text.strip():
                        lines.append((spans_text, bbox[1], bbox[3]))
            pages_margin_lines.append(lines)

        boilerplate = _detect_repeated_margin_lines(pages_margin_lines, page_heights)

        # Second pass: full extraction preserving 1-based pdf_page & continuation table headers
        pages_data: list[dict[str, Any]] = []
        low_text_pages: list[int] = []
        empty_pages: list[int] = []
        total_tables = 0
        usable_text_pages = 0
        prev_header_spec: list[tuple[float, float, str]] | None = None
        prev_continued = False

        for idx, page in enumerate(doc):
            pdf_page = idx + 1
            printed_label = _extract_printed_label(page)
            tables, table_rects, last_hdr = _extract_tables_from_page(
                page,
                inherited_header_spec=prev_header_spec if prev_continued else None,
            )
            total_tables += len(tables)

            text_dict = page.get_text("dict")
            blocks_out: list[dict[str, Any]] = []
            block_counter = 0

            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                b_rect = fitz.Rect(block.get("bbox", (0, 0, 0, 0)))
                raw_lines: list[str] = []
                page_h = page.rect.height
                for line in block.get("lines", []):
                    line_text = "".join(s.get("text", "") for s in line.get("spans", []))
                    lb = line.get("bbox", (0, 0, 0, 0))
                    norm_line = normalize_text(line_text)
                    if not norm_line:
                        continue
                    in_margin = page_h > 0 and (lb[3] <= page_h * 0.10 or lb[1] >= page_h * 0.90)
                    if in_margin and norm_line in boilerplate:
                        continue
                    raw_lines.append(line_text.rstrip())

                raw_text = "\n".join(raw_lines).strip()
                if not raw_text:
                    continue

                in_table = any(
                    (b_rect & tr).get_area() > 0.5 * max(b_rect.get_area(), 1.0)
                    for tr in table_rects
                )
                blocks_out.append(
                    {
                        "block_id": f"p{pdf_page}_b{block_counter}",
                        "bbox": [round(v, 2) for v in block.get("bbox", (0, 0, 0, 0))],
                        "raw_text": raw_text,
                        "in_table": in_table,
                    }
                )
                block_counter += 1

            full_raw_text = "\n".join(b["raw_text"] for b in blocks_out).strip()
            visible_chars = len(re.sub(r"\s+", "", full_raw_text))
            warnings: list[str] = []
            if visible_chars == 0:
                empty_pages.append(pdf_page)
                warnings.append("empty_page")
            elif visible_chars < MIN_VISIBLE_CHARS_FLAG:
                low_text_pages.append(pdf_page)
                warnings.append("low_visible_chars")
            else:
                usable_text_pages += 1

            if "\ufffd" in full_raw_text:
                warnings.append("replacement_char_detected")

            prev_header_spec = last_hdr
            prev_continued = "to be continued" in full_raw_text.lower()

            pages_data.append(
                {
                    "doc_id": doc_id,
                    "pdf_page": pdf_page,
                    "printed_label": printed_label,
                    "width": round(page.rect.width, 2),
                    "height": round(page.rect.height, 2),
                    "blocks": blocks_out,
                    "tables": tables,
                    "visible_chars": visible_chars,
                    "extracted_rows": sum(len(t["rows"]) for t in tables),
                    "warnings": warnings,
                }
            )

        if usable_text_pages == 0:
            raise SourceValidationError(
                f"PDF contains no usable extractable text across all {page_count} pages."
            )
        sparse_ratio = usable_text_pages / page_count
        if sparse_ratio < MIN_USABLE_TEXT_PAGES_RATIO:
            # Diagnostic indicator rather than hard rejection for valid diagram/sparse PDFs
            low_text_pages = sorted(set(low_text_pages))

        meta = doc.metadata or {}
        manifest = SourceManifest(
            doc_id=doc_id,
            title=title or meta.get("title") or path.stem,
            university=university or "Unspecified",
            scheme=scheme or "Unspecified",
            edition=edition or "Unspecified",
            pages=page_count,
            byte_size=byte_size,
            url=url,
            accessed_on=accessed_on or dt.date.today().isoformat(),
            extraction_version=EXTRACTION_VERSION,
            low_text_pages=low_text_pages,
            empty_pages=empty_pages,
            total_tables=total_tables,
        )
        return manifest, pages_data
    finally:
        doc.close()


def save_extracted_source(
    out_dir: str | Path,
    manifest: SourceManifest,
    pages_data: list[dict[str, Any]],
) -> None:
    """Persist source manifest and page records as UTF-8 JSON/JSONL."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "source_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(manifest), f, indent=2, ensure_ascii=False)
    with (out / "pages.jsonl").open("w", encoding="utf-8") as f:
        for page in pages_data:
            f.write(json.dumps(page, ensure_ascii=False) + "\n")
