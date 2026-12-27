"""PDF validation, page extraction, table parsing, and source manifest generation."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

EXTRACTION_VERSION = "1.0.0"
MIN_PAGES = 40
MIN_VISIBLE_CHARS_FLAG = 40
MIN_USABLE_TEXT_PAGES_RATIO = 0.25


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


def _detect_repeated_margin_lines(pages_lines: list[list[tuple[str, float, float]]], page_heights: list[float]) -> set[str]:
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
            if not norm or len(norm) > 120:
                continue
            # Only consider top 8% or bottom 8% of the page as candidate boilerplate
            if y1 <= height * 0.08 or y0 >= height * 0.92:
                # Ignore pure page numbers if they vary; normalize digits for pattern check
                if norm not in seen_on_page:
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


def _extract_tables_from_page(page: fitz.Page) -> tuple[list[dict[str, Any]], list[fitz.Rect]]:
    """Extract structured tables with column headers and bounding boxes using PyMuPDF."""
    tables_out: list[dict[str, Any]] = []
    table_rects: list[fitz.Rect] = []
    try:
        finder = page.find_tables()
    except Exception:
        return tables_out, table_rects

    for t_idx, tab in enumerate(finder.tables):
        rect = fitz.Rect(tab.bbox)
        raw_rows = tab.extract()
        if not raw_rows:
            continue
        cleaned_rows: list[list[str]] = []
        for row in raw_rows:
            cleaned_rows.append([normalize_text(cell or "") for cell in row])
        # Filter out completely empty rows and completely empty columns
        non_empty_rows = [r for r in cleaned_rows if any(c for c in r)]
        if not non_empty_rows:
            continue
        num_cols = max(len(r) for r in non_empty_rows)
        keep_cols = [
            c_idx
            for c_idx in range(num_cols)
            if any(c_idx < len(r) and r[c_idx] for r in non_empty_rows)
        ]
        if keep_cols:
            non_empty_rows = [
                [r[c_idx] if c_idx < len(r) else "" for c_idx in keep_cols]
                for r in non_empty_rows
            ]
        headers = non_empty_rows[0]
        data_rows = non_empty_rows[1:] if len(non_empty_rows) > 1 else []
        table_rects.append(rect)
        tables_out.append(
            {
                "table_index": t_idx,
                "bbox": [round(v, 2) for v in tab.bbox],
                "headers": headers,
                "rows": data_rows,
                "raw_rows": non_empty_rows,
            }
        )
    return tables_out, table_rects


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
    """Validate a PDF and extract page-by-page blocks, tables, and audit warnings."""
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

        # Second pass: full extraction preserving 1-based pdf_page
        pages_data: list[dict[str, Any]] = []
        low_text_pages: list[int] = []
        empty_pages: list[int] = []
        total_tables = 0
        usable_text_pages = 0

        for idx, page in enumerate(doc):
            pdf_page = idx + 1
            printed_label = _extract_printed_label(page)
            tables, table_rects = _extract_tables_from_page(page)
            total_tables += len(tables)

            text_dict = page.get_text("dict")
            blocks_out: list[dict[str, Any]] = []
            block_counter = 0

            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                b_rect = fitz.Rect(block.get("bbox", (0, 0, 0, 0)))
                # Keep raw lines, skipping verified boilerplate in top/bottom margins
                raw_lines: list[str] = []
                page_h = page.rect.height
                for line in block.get("lines", []):
                    line_text = "".join(s.get("text", "") for s in line.get("spans", []))
                    lb = line.get("bbox", (0, 0, 0, 0))
                    norm_line = normalize_text(line_text)
                    if not norm_line:
                        continue
                    in_margin = page_h > 0 and (lb[3] <= page_h * 0.08 or lb[1] >= page_h * 0.92)
                    if in_margin and norm_line in boilerplate:
                        continue
                    raw_lines.append(line_text.rstrip())

                raw_text = "\n".join(raw_lines).strip()
                if not raw_text:
                    continue

                # Check if block is mostly inside a detected table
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

            # Flag suspect replacement chars / garbled encoding
            if "\ufffd" in full_raw_text:
                warnings.append("replacement_char_detected")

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

        if usable_text_pages / page_count < MIN_USABLE_TEXT_PAGES_RATIO:
            raise SourceValidationError(
                f"PDF appears predominantly scanned or empty: only {usable_text_pages}/{page_count} "
                f"pages have >= {MIN_VISIBLE_CHARS_FLAG} visible characters."
            )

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
