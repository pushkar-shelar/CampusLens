"""Adaptive dense and hybrid (RRF) retrieval with long-query decomposition, parent-child expansion, and token-aware packing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from campuslens.index import EncoderProtocol, LoadedIndex, count_wordpieces, tokenize_for_bm25
from campuslens.source import normalize_text


class QueryValidationError(ValueError):
    """Raised only when a user query is empty/whitespace."""


@dataclass
class SearchResult:
    arm: str
    normalized_query: str
    sub_queries: list[str]
    ranked_ids: list[str]
    included_ids: list[str]
    dropped_ids: list[str]
    passages: list[dict[str, Any]]
    dense_scores: dict[str, float]
    bm25_scores: dict[str, float]
    rrf_scores: dict[str, float]
    complexity: str = "simple"
    adaptive_depth: int = 20
    expanded_ids: list[str] = field(default_factory=list)


def validate_query(question: str, tokenizer: Any | None = None, max_tokens: int | None = None) -> str:
    """Normalize query without artificial character or token rejection limits."""
    if not question or not question.strip():
        raise QueryValidationError("Please enter a non-empty question.")
    norm = normalize_text(question)
    if not norm:
        raise QueryValidationError("Please enter a non-empty question.")
    return norm


def decompose_query(norm_query: str) -> list[str]:
    """Decompose long or multi-part questions into individual sub-questions without losing content."""
    # Split on numbered markers like (1), (2), 1), 2) or semicolons / question marks
    parts = re.split(r"(?<=[?;])\s+|\s+(?=\(\d+\)|\b\d+\)\s)", norm_query)
    cleaned = [p.strip(" ;") for p in parts if p and len(p.strip(" ;")) >= 4]
    if len(cleaned) <= 1:
        return [norm_query]
    # Include the full normalized query as well when short enough, or all sub-parts
    return cleaned


def segment_text_for_encoder(text: str, tokenizer: Any | None, max_tokens: int = 240) -> list[str]:
    """Split a long query/sub-query into valid MiniLM segments (<= max_tokens) so nothing is silently truncated."""
    if tokenizer is None:
        return [text]
    if count_wordpieces(tokenizer, text) <= max_tokens:
        return [text]

    words = text.split()
    segments: list[str] = []
    cur: list[str] = []
    for w in words:
        trial = " ".join(cur + [w])
        if cur and count_wordpieces(tokenizer, trial) > max_tokens:
            segments.append(" ".join(cur))
            # 16-word overlap to preserve cross-boundary context
            cur = cur[-min(16, len(cur)) :] + [w]
            while len(cur) > 1 and count_wordpieces(tokenizer, " ".join(cur)) > max_tokens:
                cur.pop(0)
        else:
            cur.append(w)
    if cur:
        segments.append(" ".join(cur))
    return segments or [text]


def analyze_query_complexity(norm_query: str, sub_queries: list[str], total_chunks: int) -> tuple[str, int]:
    """Classify query complexity and compute adaptive retrieval depth from document size."""
    q_low = norm_query.lower()
    codes = re.findall(r"\b[A-Z]{2,6}[-_]?\d{2,5}[A-Z]?\b", norm_query)
    multi_markers = ("compare", "difference", "both", "all", "total", "sum", "prerequisite", "list", "between", "across")
    has_multi = any(m in q_low for m in multi_markers)

    if len(sub_queries) >= 2 or len(codes) >= 2 or has_multi or len(norm_query) > 220:
        complexity = "complex"
        depth = min(total_chunks, max(40, int(total_chunks * 0.15)))
    elif len(codes) == 1 or len(norm_query) > 100:
        complexity = "moderate"
        depth = min(total_chunks, max(30, int(total_chunks * 0.08)))
    else:
        complexity = "simple"
        depth = min(total_chunks, max(20, int(total_chunks * 0.05)))
    return complexity, max(1, depth)


def _dense_top_k(
    index: LoadedIndex,
    query_vec: np.ndarray,
    depth: int,
) -> tuple[list[str], dict[str, float]]:
    """Compute exact normalized dot products and return top-k chunk IDs."""
    scores = index.vectors @ query_vec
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
    candidate_depth: int | None = None,
    context_limit: int | None = None,
    rrf_k: int = 60,
    max_query_tokens: int = 240,
    evidence_token_budget: int | None = None,
    context_char_budget: int | None = None,
) -> SearchResult:
    """
    Adaptive retrieval supporting long/multi-part query decomposition, multi-segment encoding,
    parent-child/neighbor expansion, and token-aware packing.
    """
    arm_upper = arm.strip().upper()
    if arm_upper not in ("A", "B"):
        raise ValueError(f"Unsupported retrieval arm: {arm!r}. Expected 'A' or 'B'.")

    norm_query = validate_query(question)
    tokenizer = getattr(encoder, "tokenizer", None)
    sub_queries = decompose_query(norm_query)
    complexity, adaptive_depth = analyze_query_complexity(norm_query, sub_queries, len(index.chunks))
    eff_depth = candidate_depth if (candidate_depth and candidate_depth > 0) else adaptive_depth

    # Encode each sub-query (splitting any long sub-query into <= max_query_tokens segments)
    per_sub_ranked: list[list[str]] = []
    agg_dense: dict[str, float] = {}
    agg_bm25: dict[str, float] = {}
    agg_rrf: dict[str, float] = {}

    for sq in sub_queries:
        segments = segment_text_for_encoder(sq, tokenizer, max_tokens=max_query_tokens)
        seg_vecs = np.asarray(
            encoder.encode(segments, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
        # Max-pool dense scores across segments of this sub-query
        dense_sub_scores: dict[str, float] = {}
        for s_idx in range(seg_vecs.shape[0]):
            d_ids, d_map = _dense_top_k(index, seg_vecs[s_idx], eff_depth)
            for cid, sc in d_map.items():
                if sc > dense_sub_scores.get(cid, -1e9):
                    dense_sub_scores[cid] = sc
                if sc > agg_dense.get(cid, -1e9):
                    agg_dense[cid] = sc
        dense_ids = sorted(dense_sub_scores.keys(), key=lambda c: (-dense_sub_scores[c], c))[:eff_depth]

        if arm_upper == "A":
            per_sub_ranked.append(dense_ids)
        else:
            lexical_ids, bm25_map = _bm25_top_k(index, sq, eff_depth)
            for cid, sc in bm25_map.items():
                if sc > agg_bm25.get(cid, -1e9):
                    agg_bm25[cid] = sc
            if lexical_ids:
                fused_ids, rrf_map = reciprocal_rank_fusion(dense_ids, lexical_ids, rrf_k=rrf_k)
                # Boost chunks that contain an exact alphanumeric course code from the query
                q_codes = [c.lower() for c in re.findall(r"\b[A-Z]{2,6}[-_]?\d{2,5}[A-Z]?\b", sq)]
                if q_codes:
                    for cid in fused_ids:
                        ext_low = index.chunk_by_id[cid]["original_extract"].lower()
                        if any(code in ext_low for code in q_codes):
                            rrf_map[cid] = rrf_map.get(cid, 0.0) + 0.05
                    fused_ids = sorted(fused_ids, key=lambda c: (-rrf_map[c], c))
                for cid, sc in rrf_map.items():
                    agg_rrf[cid] = max(agg_rrf.get(cid, 0.0), sc)
                per_sub_ranked.append(fused_ids)
            else:
                per_sub_ranked.append(dense_ids)

    # Interleave / fuse across sub-queries so every sub-question is represented
    ranked_ids: list[str] = []
    seen_ranked: set[str] = set()
    max_len = max((len(lst) for lst in per_sub_ranked), default=0)
    for pos in range(max_len):
        for lst in per_sub_ranked:
            if pos < len(lst):
                cid = lst[pos]
                if cid not in seen_ranked:
                    seen_ranked.add(cid)
                    ranked_ids.append(cid)

    # Parent-child & neighbor expansion for prose/complex queries
    expanded_ids: list[str] = []
    expansion_candidates: list[str] = []
    if complexity in ("moderate", "complex"):
        top_seeds = ranked_ids[: min(5, len(ranked_ids))]
        for seed_id in top_seeds:
            seed = index.chunk_by_id[seed_id]
            if seed.get("type") == "prose":
                for nb_key in ("prev_chunk_id", "next_chunk_id"):
                    nb_id = seed.get(nb_key)
                    if nb_id and nb_id in index.chunk_by_id and nb_id not in seen_ranked:
                        nb = index.chunk_by_id[nb_id]
                        # Only expand same-page or same-heading prose neighbors to avoid irrelevant noise
                        if nb.get("pdf_page") == seed.get("pdf_page") or (
                            seed.get("heading") and nb.get("heading") == seed.get("heading")
                        ):
                            expansion_candidates.append(nb_id)
                            seen_ranked.add(nb_id)

    # Dynamic token-aware packing: keep context focused so small local LLMs don't drown in noise
    tok_budget = evidence_token_budget if (evidence_token_budget and evidence_token_budget > 0) else 2400
    char_budget = context_char_budget if (context_char_budget and context_char_budget > 0) else tok_budget * 4
    default_limit = 8 if complexity == "simple" else (10 if complexity == "moderate" else 12)
    max_passages = context_limit if (context_limit and context_limit > 0) else default_limit

    seen_spans: set[tuple[int, str]] = set()
    included_ids: list[str] = []
    dropped_ids: list[str] = []
    passages: list[dict[str, Any]] = []
    used_tokens = 0
    used_chars = 0

    for cid in ranked_ids + expansion_candidates:
        chunk = index.chunk_by_id[cid]
        span_key = (int(chunk["pdf_page"]), normalize_text(chunk["original_extract"]))
        if span_key in seen_spans:
            dropped_ids.append(cid)
            continue
        seen_spans.add(span_key)

        if len(included_ids) >= max_passages:
            dropped_ids.append(cid)
            continue

        c_tokens = int(chunk.get("token_count") or max(1, len(chunk["original_extract"]) // 4))
        c_chars = len(chunk["index_text"])
        if included_ids and (used_tokens + c_tokens > tok_budget or used_chars + c_chars > char_budget):
            dropped_ids.append(cid)
            continue

        used_tokens += c_tokens
        used_chars += c_chars
        included_ids.append(cid)
        passages.append(chunk)
        if cid in expansion_candidates:
            expanded_ids.append(cid)

    return SearchResult(
        arm=arm_upper,
        normalized_query=norm_query,
        sub_queries=sub_queries,
        ranked_ids=ranked_ids,
        included_ids=included_ids,
        dropped_ids=dropped_ids,
        passages=passages,
        dense_scores=agg_dense,
        bm25_scores=agg_bm25,
        rrf_scores=agg_rrf,
        complexity=complexity,
        adaptive_depth=eff_depth,
        expanded_ids=expanded_ids,
    )
