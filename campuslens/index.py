"""Deterministic tokenizer-aware chunking, dense/BM25 indexing, and atomic persistence."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from campuslens.resources import compute_adaptive_batch_size
from campuslens.source import normalize_text

CHUNKING_VERSION = "1.0.0"


class IndexError(RuntimeError):
    """Raised when an index is missing, corrupt, or stale."""


class EncoderProtocol(Protocol):
    """Minimal encoder interface for both SentenceTransformer and test doubles."""

    tokenizer: Any

    def encode(
        self,
        sentences: list[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        ...


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text for BM25, preserving decimals (e.g. 0.5), whole course codes, and parts."""
    norm = normalize_text(text).lower()
    raw_tokens = re.findall(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*", norm)
    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        # Split hyphen/slash/underscore codes (keep decimal numbers like 0.5 intact as well)
        parts = re.split(r"[-_/]", tok)
        if len(parts) > 1:
            for p in parts:
                if p and p != tok:
                    tokens.append(p)
        for p in parts:
            subparts = re.findall(r"[a-z]+|\d+(?:\.\d+)?", p)
            if len(subparts) > 1:
                for sp in subparts:
                    if sp != tok and sp not in parts:
                        tokens.append(sp)
    return tokens


def count_wordpieces(tokenizer: Any, text: str) -> int:
    """Count token length with special tokens active and truncation disabled."""
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
        verbose=False,
    )
    return len(encoded["input_ids"])


def _split_text_to_fit(
    tokenizer: Any,
    text: str,
    prefix: str,
    target_tokens: int,
    overlap_tokens: int,
    max_tokens: int,
) -> list[str]:
    """Split text into chunks whose prefixed form never exceeds max_tokens."""
    prefix_tokens = count_wordpieces(tokenizer, prefix) if prefix else 0
    # Reserve at least 16 tokens for body even if prefix is long
    effective_target = max(16, target_tokens - prefix_tokens)
    effective_max = max(24, max_tokens - prefix_tokens)
    effective_overlap = min(overlap_tokens, max(0, effective_target // 2))

    # First check if the whole text fits
    full_candidate = f"{prefix}{text}" if prefix else text
    if count_wordpieces(tokenizer, full_candidate) <= max_tokens:
        return [text]

    # Split into sentences/lines first
    units = [u.strip() for u in re.split(r"(?<=[.!?])\s+|\n+", text) if u.strip()]
    if not units:
        units = [text]

    # Further split any single unit that exceeds effective_max
    bounded_units: list[str] = []
    for unit in units:
        candidate = f"{prefix}{unit}" if prefix else unit
        if count_wordpieces(tokenizer, candidate) <= max_tokens:
            bounded_units.append(unit)
        else:
            # Split by whitespace words, then hard character/token bisection if a single token is huge
            words = unit.split()
            if len(words) > 1:
                cur_words: list[str] = []
                for w in words:
                    trial = " ".join(cur_words + [w])
                    trial_full = f"{prefix}{trial}" if prefix else trial
                    if cur_words and count_wordpieces(tokenizer, trial_full) > max_tokens:
                        bounded_units.append(" ".join(cur_words))
                        cur_words = [w]
                    else:
                        cur_words.append(w)
                if cur_words:
                    tail = " ".join(cur_words)
                    if count_wordpieces(tokenizer, f"{prefix}{tail}" if prefix else tail) <= max_tokens:
                        bounded_units.append(tail)
                    else:
                        bounded_units.extend(_bisect_long_string(tokenizer, tail, prefix, max_tokens))
            else:
                bounded_units.extend(_bisect_long_string(tokenizer, unit, prefix, max_tokens))

    # Pack bounded_units into chunks up to target_tokens with overlap
    chunks: list[str] = []
    idx = 0
    while idx < len(bounded_units):
        cur: list[str] = []
        j = idx
        while j < len(bounded_units):
            trial = " ".join(cur + [bounded_units[j]])
            trial_full = f"{prefix}{trial}" if prefix else trial
            tok_len = count_wordpieces(tokenizer, trial_full)
            if cur and (tok_len > target_tokens or tok_len > max_tokens):
                break
            cur.append(bounded_units[j])
            j += 1
        chunk_text = " ".join(cur).strip()
        if chunk_text:
            chunks.append(chunk_text)
        if j >= len(bounded_units):
            break
        # Step back for overlap, ensuring forward progress (next_idx > idx)
        overlap_acc = 0
        back = j
        while back > idx + 1 and overlap_acc < effective_overlap:
            back -= 1
            overlap_acc += count_wordpieces(tokenizer, bounded_units[back])
        idx = max(idx + 1, back)

    return chunks


def _bisect_long_string(tokenizer: Any, s: str, prefix: str, max_tokens: int) -> list[str]:
    """Deterministically split a single unbreakable string so every piece fits max_tokens."""
    pieces: list[str] = []
    start = 0
    n = len(s)
    while start < n:
        lo = start + 1
        hi = n
        best = start + 1
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = f"{prefix}{s[start:mid]}" if prefix else s[start:mid]
            if count_wordpieces(tokenizer, cand) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        pieces.append(s[start:best])
        start = best  # Guaranteed >= start + 1
    return pieces


def _make_chunk_id(doc_id: str, pdf_page: int, span_idx: int, extract: str) -> str:
    """Derive deterministic chunk ID from document hash, page, span, version, and normalized text."""
    payload = f"{doc_id}|{pdf_page}|{span_idx}|{CHUNKING_VERSION}|{normalize_text(extract)}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"p{pdf_page:03d}_c{span_idx:03d}_{digest}"


def _detect_heading_from_blocks(blocks: list[dict[str, Any]]) -> str:
    """Extract informative section/semester headings, skipping bare 'Page N' lines."""
    collected: list[str] = []
    for b in blocks:
        if b.get("in_table"):
            continue
        for raw_line in b.get("raw_text", "").split("\n"):
            line = normalize_text(raw_line)
            if not line or len(line) < 4 or len(line) > 110:
                continue
            if re.match(r"^page\s+\d+$", line.lower()):
                continue
            if line.startswith("*") or line.startswith("$") or line.startswith("#"):
                continue
            collected.append(line)
            if len(collected) >= 3 or sum(len(x) for x in collected) >= 140:
                return " | ".join(collected)
    return " | ".join(collected)


def build_chunks_for_pages(
    pages_data: list[dict[str, Any]],
    tokenizer: Any,
    *,
    target_tokens: int = 192,
    overlap: int = 32,
    max_tokens: int = 240,
) -> list[dict[str, Any]]:
    """Convert extracted pages into single-page, tokenizer-bounded child chunks with parent_id & neighbor links."""
    chunks: list[dict[str, Any]] = []

    for page in pages_data:
        doc_id = page["doc_id"]
        pdf_page = page["pdf_page"]
        blocks = page.get("blocks", [])
        tables = page.get("tables", [])
        page_heading = _detect_heading_from_blocks(blocks)
        span_idx = 0
        page_chunks: list[dict[str, Any]] = []

        # 1. Table chunks: preserve headers + units + row alignment
        for t in tables:
            prefix = f"[Page {pdf_page}] {page_heading}\n" if page_heading else f"[Page {pdf_page}]\n"
            headers = t.get("headers", [])
            parent_id = f"p{pdf_page:03d}_table_{t.get('table_index', 0)}"
            for r_idx, row in enumerate(t.get("rows", [])):
                row_pairs = []
                structured_row: dict[str, str] = {}
                for c_idx, val in enumerate(row):
                    if not val:
                        continue
                    col_name = headers[c_idx] if c_idx < len(headers) and headers[c_idx] else f"Col{c_idx+1}"
                    row_pairs.append(f"{col_name}: {val}")
                    structured_row[col_name] = val
                row_text = " | ".join(row_pairs) if row_pairs else " | ".join(row)
                if not row_text.strip():
                    continue
                sub_texts = _split_text_to_fit(
                    tokenizer, row_text, prefix, target_tokens, overlap, max_tokens
                )
                for sub in sub_texts:
                    index_text = f"{prefix}{sub}".strip()
                    tok_count = count_wordpieces(tokenizer, index_text)
                    cid = _make_chunk_id(doc_id, pdf_page, span_idx, sub)
                    page_chunks.append(
                        {
                            "chunk_id": cid,
                            "doc_id": doc_id,
                            "pdf_page": pdf_page,
                            "parent_id": parent_id,
                            "block_ids": [],
                            "heading": page_heading,
                            "original_extract": sub,
                            "index_text": index_text,
                            "token_count": tok_count,
                            "type": "table_row",
                            "table_index": t.get("table_index"),
                            "row_index": r_idx,
                            "structured_row": structured_row,
                        }
                    )
                    span_idx += 1

        # 2. Prose / non-table blocks
        prose_blocks = [b for b in blocks if not b.get("in_table")]
        if prose_blocks:
            combined_prose = "\n".join(b["raw_text"] for b in prose_blocks)
            block_ids = [b["block_id"] for b in prose_blocks]
            prefix = f"[Page {pdf_page}] {page_heading}\n" if page_heading else f"[Page {pdf_page}]\n"
            parent_id = f"p{pdf_page:03d}_prose"
            sub_texts = _split_text_to_fit(
                tokenizer, combined_prose, prefix, target_tokens, overlap, max_tokens
            )
            for sub in sub_texts:
                index_text = f"{prefix}{sub}".strip()
                tok_count = count_wordpieces(tokenizer, index_text)
                cid = _make_chunk_id(doc_id, pdf_page, span_idx, sub)
                page_chunks.append(
                    {
                        "chunk_id": cid,
                        "doc_id": doc_id,
                        "pdf_page": pdf_page,
                        "parent_id": parent_id,
                        "block_ids": block_ids,
                        "heading": page_heading,
                        "original_extract": sub,
                        "index_text": index_text,
                        "token_count": tok_count,
                        "type": "prose",
                    }
                )
                span_idx += 1

        chunks.extend(page_chunks)

    # Link sequential neighbor chunks across the entire document for context expansion
    for i, c in enumerate(chunks):
        c["prev_chunk_id"] = chunks[i - 1]["chunk_id"] if i > 0 else None
        c["next_chunk_id"] = chunks[i + 1]["chunk_id"] if i + 1 < len(chunks) else None

    return chunks


def load_local_encoder(model_path_or_id: str | Path, local_only: bool = True) -> EncoderProtocol:
    """Load SentenceTransformer encoder from a pinned local directory or cache."""
    if local_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(str(model_path_or_id), device="cpu", local_files_only=local_only)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class LoadedIndex:
    manifest: dict[str, Any]
    source_manifest: dict[str, Any]
    chunks: list[dict[str, Any]]
    vectors: np.ndarray
    bm25: BM25Okapi
    bm25_tokens: list[list[str]]
    chunk_by_id: dict[str, dict[str, Any]]
    id_to_pos: dict[str, int]


def build_and_save_index(
    index_dir: str | Path,
    source_manifest: dict[str, Any],
    pages_data: list[dict[str, Any]],
    encoder: EncoderProtocol,
    *,
    encoder_id: str,
    encoder_revision: str = "local",
    target_tokens: int = 192,
    overlap: int = 32,
    max_tokens: int = 240,
    normalize: bool = True,
) -> dict[str, Any]:
    """Build dense + BM25 index in a temporary directory, verify, and atomically swap into index_dir."""
    target_dir = Path(index_dir)
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = target_dir.parent / f".{target_dir.name}.tmp_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        chunks = build_chunks_for_pages(
            pages_data,
            encoder.tokenizer,
            target_tokens=target_tokens,
            overlap=overlap,
            max_tokens=max_tokens,
        )
        if not chunks:
            raise IndexError("No chunks were produced from the document.")

        texts = [c["index_text"] for c in chunks]
        batch_size = compute_adaptive_batch_size()
        try:
            encoded = encoder.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=normalize,
                show_progress_bar=False,
            )
        except TypeError:
            encoded = encoder.encode(texts, normalize_embeddings=normalize, show_progress_bar=False)
        vectors = np.asarray(encoded, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise IndexError(f"Vector shape mismatch: {vectors.shape} vs {len(chunks)} chunks.")
        if not np.all(np.isfinite(vectors)):
            raise IndexError("Non-finite values detected in embedding vectors.")

        bm25_tokens = [tokenize_for_bm25(t) for t in texts]

        chunks_path = tmp_dir / "chunks.jsonl"
        vectors_path = tmp_dir / "vectors.npy"
        bm25_path = tmp_dir / "bm25_tokens.jsonl"
        source_path = tmp_dir / "source_manifest.json"
        pages_path = tmp_dir / "pages.jsonl"

        with chunks_path.open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

        np.save(vectors_path, vectors, allow_pickle=False)

        with bm25_path.open("w", encoding="utf-8") as f:
            for toks in bm25_tokens:
                f.write(json.dumps(toks, ensure_ascii=False) + "\n")

        with source_path.open("w", encoding="utf-8") as f:
            json.dump(source_manifest, f, indent=2, ensure_ascii=False)

        with pages_path.open("w", encoding="utf-8") as f:
            for p in pages_data:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

        tokenizer_version = str(getattr(encoder.tokenizer, "name_or_path", encoder_id))
        index_manifest = {
            "doc_id": source_manifest["doc_id"],
            "chunking_version": CHUNKING_VERSION,
            "chunker_settings": {
                "target_tokens": target_tokens,
                "overlap": overlap,
                "max_tokens": max_tokens,
                "normalize": normalize,
            },
            "encoder_id": encoder_id,
            "encoder_revision": encoder_revision,
            "tokenizer_version": tokenizer_version,
            "vector_shape": list(vectors.shape),
            "chunk_count": len(chunks),
            "ordered_chunk_ids": [c["chunk_id"] for c in chunks],
            "artifact_hashes": {
                "chunks.jsonl": _sha256_file(chunks_path),
                "vectors.npy": _sha256_file(vectors_path),
                "bm25_tokens.jsonl": _sha256_file(bm25_path),
            },
        }
        with (tmp_dir / "index_manifest.json").open("w", encoding="utf-8") as f:
            json.dump(index_manifest, f, indent=2, ensure_ascii=False)

        # Atomic-style swap preserving old index on failure
        backup_dir = None
        if target_dir.exists():
            backup_dir = target_dir.parent / f".{target_dir.name}.bak_{uuid.uuid4().hex[:8]}"
            target_dir.rename(backup_dir)
        try:
            tmp_dir.rename(target_dir)
        except Exception:
            if backup_dir and backup_dir.exists() and not target_dir.exists():
                backup_dir.rename(target_dir)
            raise
        if backup_dir and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

        return index_manifest
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def load_index(
    index_dir: str | Path,
    *,
    expected_doc_id: str | None = None,
    expected_encoder_id: str | None = None,
    expected_encoder_revision: str | None = None,
) -> LoadedIndex:
    """Load and verify integrity & freshness of an index directory."""
    idx_path = Path(index_dir)
    manifest_path = idx_path / "index_manifest.json"
    source_path = idx_path / "source_manifest.json"
    chunks_path = idx_path / "chunks.jsonl"
    vectors_path = idx_path / "vectors.npy"
    bm25_path = idx_path / "bm25_tokens.jsonl"

    for p in (manifest_path, source_path, chunks_path, vectors_path, bm25_path):
        if not p.exists():
            raise IndexError(f"Missing index artifact: {p}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    with source_path.open("r", encoding="utf-8") as f:
        source_manifest = json.load(f)

    if expected_doc_id and manifest.get("doc_id") != expected_doc_id:
        raise IndexError("Index doc_id mismatch (PDF changed). Rebuild required.")
    if expected_encoder_id and manifest.get("encoder_id") != expected_encoder_id:
        raise IndexError("Index encoder_id mismatch. Rebuild required.")
    if expected_encoder_revision and manifest.get("encoder_revision") != expected_encoder_revision:
        raise IndexError("Index encoder_revision mismatch. Rebuild required.")

    # Verify artifact hashes
    hashes = manifest.get("artifact_hashes", {})
    for name, path in (("chunks.jsonl", chunks_path), ("vectors.npy", vectors_path), ("bm25_tokens.jsonl", bm25_path)):
        if hashes.get(name) != _sha256_file(path):
            raise IndexError(f"Corrupt or modified index artifact: {name}")

    chunks: list[dict[str, Any]] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))

    vectors = np.load(vectors_path, allow_pickle=False)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise IndexError("Vector row count does not match chunk count.")
    if not np.all(np.isfinite(vectors)):
        raise IndexError("Non-finite values in loaded vectors.")

    ordered_ids = manifest.get("ordered_chunk_ids", [])
    if [c["chunk_id"] for c in chunks] != ordered_ids:
        raise IndexError("Chunk IDs do not match manifest ordered_chunk_ids.")

    bm25_tokens: list[list[str]] = []
    with bm25_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                bm25_tokens.append(json.loads(line))
    if len(bm25_tokens) != len(chunks):
        raise IndexError("BM25 token count does not match chunk count.")

    bm25 = BM25Okapi(bm25_tokens, k1=1.5, b=0.75)
    chunk_by_id = {c["chunk_id"]: c for c in chunks}
    id_to_pos = {c["chunk_id"]: i for i, c in enumerate(chunks)}

    return LoadedIndex(
        manifest=manifest,
        source_manifest=source_manifest,
        chunks=chunks,
        vectors=vectors,
        bm25=bm25,
        bm25_tokens=bm25_tokens,
        chunk_by_id=chunk_by_id,
        id_to_pos=id_to_pos,
    )
