"""Dense and hybrid (RRF) retrieval with deterministic tie-breaking and token-budget packing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from campuslens.index import EncoderProtocol, LoadedIndex, count_wordpieces, tokenize_for_bm25
from campuslens.source import normalize_text

MAX_QUERY_CHARS = 600


class QueryValidationError(ValueError):
    """Raised when a user query is empty, exceeds character limit, or overflows tokenizer."""


@dataclass
class SearchResult:
    arm: str
    normalized_query: str
    ranked_ids: list[str]
    included_ids: list[str]
    dropped_ids: list[str]
    passages: list[dict[str, Any]]
    dense_scores: dict[str, float]
    bm25_scores: dict[str, float]
    rrf_scores: dict[str, float]


def validate_query(question: str, tokenizer: Any | None = None, max_tokens: int = 240) -> str:
    """Validate and normalize query without silent rewriting."""
    if not question or not question.strip():
        raise QueryValidationError("Please enter a non-empty question.")
    if len(question) > MAX_QUERY_CHARS:
        raise QueryValidationError(
            f"Question is too long ({len(question)} characters). Please shorten it to {MAX_QUERY_CHARS} characters or fewer."
        )
    norm = normalize_text(question)
    if not norm:
        raise QueryValidationError("Please enter a non-empty question.")
    if tokenizer is not None:
        tok_count = count_wordpieces(tokenizer, norm)
        if tok_count > max_tokens:
            raise QueryValidationError(
                f"Question exceeds the encoder token limit ({tok_count} > {max_tokens} tokens). Please shorten it."
            )
    return norm


def _dense_top_k(
    index: LoadedIndex,
    query_vec: np.ndarray,
    depth: int,
) -> tuple[list[str], dict[str, float]]:
    """Compute exact normalized dot products and return top-k chunk IDs."""
    scores = index.vectors @ query_vec
    # Stable sort: descending score, tie-break by chunk_id ascending
    order = sorted(
        range(len(index.chunks)),
        key=lambda i: (-float(scores[i]), index.chunks[i]["chunk_id"]),
    )
    top_indices = order[:depth]
    ranked_ids = [index.chunks[i]["chunk_id"] for i in top_indices]
    score_map = {index.chunks[i]["chunk_id"]: float(scores[i]) for i in top_indices}
    return ranked_ids, score_map


def _bm25_top_k(
    index: LoadedIndex,
    norm_query: str,
    depth: int,
) -> tuple[list[str], dict[str, float]]:
    """Run BM25 over stored tokens and return up to depth meaningful (>0) matches."""
    q_tokens = tokenize_for_bm25(norm_query)
    if not q_tokens:
        return [], {}
    scores = index.bm25.get_scores(q_tokens)
    positive = [i for i, s in enumerate(scores) if float(s) > 0.0]
    if not positive:
        return [], {}
    positive.sort(key=lambda i: (-float(scores[i]), index.chunks[i]["chunk_id"]))
    top_indices = positive[:depth]
    ranked_ids = [index.chunks[i]["chunk_id"] for i in top_indices]
    score_map = {index.chunks[i]["chunk_id"]: float(scores[i]) for i in top_indices}
    return ranked_ids, score_map


def reciprocal_rank_fusion(
    dense_ids: list[str],
    lexical_ids: list[str],
    *,
    rrf_k: int = 60,
) -> tuple[list[str], dict[str, float]]:
    """Fuse dense and lexical ranked ID lists using RRF with deterministic tie-breaking."""
    dense_rank = {cid: r + 1 for r, cid in enumerate(dense_ids)}
    lexical_rank = {cid: r + 1 for r, cid in enumerate(lexical_ids)}

    all_ids = set(dense_ids) | set(lexical_ids)
    rrf_scores: dict[str, float] = {}
    for cid in all_ids:
        score = 0.0
        if cid in dense_rank:
            score += 1.0 / (rrf_k + dense_rank[cid])
        if cid in lexical_rank:
            score += 1.0 / (rrf_k + lexical_rank[cid])
        rrf_scores[cid] = score

    # Break ties by dense rank (smaller is better), then stable chunk_id ascending
    ordered = sorted(
        all_ids,
        key=lambda cid: (
            -rrf_scores[cid],
            dense_rank.get(cid, 10**9),
            cid,
        ),
    )
    return ordered, rrf_scores


def retrieve(
    question: str,
    arm: str,
    index: LoadedIndex,
    encoder: EncoderProtocol,
    *,
    candidate_depth: int = 20,
    context_limit: int = 15,
    rrf_k: int = 60,
    max_query_tokens: int = 240,
    context_char_budget: int = 24000,
) -> SearchResult:
    """Retrieve and pack up to context_limit passages for Arm A (dense) or Arm B (hybrid)."""
    arm_upper = arm.strip().upper()
    if arm_upper not in ("A", "B"):
        raise ValueError(f"Unsupported retrieval arm: {arm!r}. Expected 'A' or 'B'.")

    norm_query = validate_query(question, getattr(encoder, "tokenizer", None), max_tokens=max_query_tokens)
    q_vec = np.asarray(
        encoder.encode([norm_query], normalize_embeddings=True, show_progress_bar=False)[0],
        dtype=np.float32,
    )

    dense_ids, dense_scores = _dense_top_k(index, q_vec, candidate_depth)

    if arm_upper == "A":
        ranked_ids = dense_ids
        bm25_scores: dict[str, float] = {}
        rrf_scores: dict[str, float] = {}
    else:
        lexical_ids, bm25_scores = _bm25_top_k(index, norm_query, candidate_depth)
        if lexical_ids:
            ranked_ids, rrf_scores = reciprocal_rank_fusion(dense_ids, lexical_ids, rrf_k=rrf_k)
        else:
            # Empty lexical result falls back cleanly to dense order
            ranked_ids = dense_ids
            rrf_scores = {cid: 1.0 / (rrf_k + r + 1) for r, cid in enumerate(dense_ids)}

    # Deduplicate identical spans and enforce context_limit + character/token budget
    seen_spans: set[tuple[int, str]] = set()
    included_ids: list[str] = []
    dropped_ids: list[str] = []
    passages: list[dict[str, Any]] = []
    used_chars = 0

    for cid in ranked_ids:
        chunk = index.chunk_by_id[cid]
        span_key = (int(chunk["pdf_page"]), normalize_text(chunk["original_extract"]))
        if span_key in seen_spans:
            dropped_ids.append(cid)
            continue
        seen_spans.add(span_key)

        if len(included_ids) >= context_limit:
            dropped_ids.append(cid)
            continue

        passage_text = chunk["index_text"]
        if included_ids and (used_chars + len(passage_text) > context_char_budget):
            dropped_ids.append(cid)
            continue

        used_chars += len(passage_text)
        included_ids.append(cid)
        passages.append(chunk)

    return SearchResult(
        arm=arm_upper,
        normalized_query=norm_query,
        ranked_ids=ranked_ids,
        included_ids=included_ids,
        dropped_ids=dropped_ids,
        passages=passages,
        dense_scores=dense_scores,
        bm25_scores=bm25_scores,
        rrf_scores=rrf_scores,
    )
