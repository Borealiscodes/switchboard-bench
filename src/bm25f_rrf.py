"""Deterministic integer BM25F, ordered-bigram proximity, and RRF (k = 60)."""

from __future__ import annotations

import re
from typing import Dict, List, Mapping, Sequence, Tuple

SCALE = 1000
STRUCT_WEIGHT = 1650
BODY_WEIGHT = 1000
BIGRAM_BONUS = 1150
SPAN_BONUS_MAX = 900
RRF_K = 60
K1_MILLI = 1200
B_MILLI = 750

TOKEN_RE = re.compile(r"[a-z0-9_:-]+")


def tokenize(text: str) -> List[str]:
    """Lowercase ASCII/alphanumeric token list preserving IDs and colons."""
    return TOKEN_RE.findall(text.lower())


def isqrt_int(value: int) -> int:
    """Exact integer floor square root."""
    if value <= 0:
        return 0
    x = value
    y = (x + 1) // 2
    while y < x:
        x = y
        y = (x + value // x) // 2
    return x


def log2_milli(num: int, den: int) -> int:
    """Integer log2(num / den) * 1000 using repeated squaring (zero floats)."""
    if num <= den or den <= 0:
        return 0
    q = (num * SCALE) // den
    whole = 0
    while q >= 2 * SCALE:
        q //= 2
        whole += 1
    frac = 0
    bit = SCALE // 2
    cur = q
    while bit > 0:
        cur = (cur * cur) // SCALE
        if cur >= 2 * SCALE:
            cur //= 2
            frac += bit
        bit //= 2
    return whole * SCALE + frac


def _count_tokens(tokens: Sequence[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1
    return counts


def _ordered_bigram_hits(query_tokens: Sequence[str], doc_tokens: Sequence[str]) -> int:
    if len(query_tokens) < 2 or len(doc_tokens) < 2:
        return 0
    doc_bigrams = {
        (doc_tokens[i], doc_tokens[i + 1]) for i in range(len(doc_tokens) - 1)
    }
    hits = 0
    for i in range(len(query_tokens) - 1):
        if (query_tokens[i], query_tokens[i + 1]) in doc_bigrams:
            hits += 1
    return hits


def _min_span_bonus(query_tokens: Sequence[str], doc_tokens: Sequence[str]) -> int:
    unique_q = list(dict.fromkeys(query_tokens))
    if not unique_q or not doc_tokens:
        return 0
    q_set = set(unique_q)
    positions: List[Tuple[int, str]] = [
        (idx, tok) for idx, tok in enumerate(doc_tokens) if tok in q_set
    ]
    if not positions:
        return 0
    covered = {tok for _, tok in positions}
    cov_num = len(covered)
    cov_den = len(unique_q)
    best_span = len(doc_tokens)
    window_counts: Dict[str, int] = {}
    left = 0
    have = 0
    for right, (r_pos, r_tok) in enumerate(positions):
        prev = window_counts.get(r_tok, 0)
        window_counts[r_tok] = prev + 1
        if prev == 0:
            have += 1
        while have == cov_num and left <= right:
            l_pos, l_tok = positions[left]
            span = r_pos - l_pos + 1
            if span < best_span:
                best_span = span
            window_counts[l_tok] -= 1
            if window_counts[l_tok] == 0:
                have -= 1
            left += 1
    cov_sq_milli = (cov_num * cov_num * SCALE) // (cov_den * cov_den)
    density_milli = min(SCALE, (cov_num * SCALE) // max(1, best_span))
    return (SPAN_BONUS_MAX * cov_sq_milli * density_milli) // (SCALE * SCALE)


def _idf_table(
    query_tokens: Sequence[str], doc_token_sets: Sequence[set[str]]
) -> Dict[str, int]:
    n_docs = len(doc_token_sets)
    table: Dict[str, int] = {}
    for term in set(query_tokens):
        df = sum(1 for s in doc_token_sets if term in s)
        # BM25+ smoothed positive IDF in milli-units
        num = n_docs - df + 1
        den = df + 1
        table[term] = SCALE + log2_milli(num + den, den)
    return table


def _bm25_term(tf_milli: int, dl_milli: int, avgdl_milli: int, idf_milli: int) -> int:
    if tf_milli <= 0:
        return 0
    norm_len = (dl_milli * SCALE) // max(1, avgdl_milli)
    len_factor = SCALE - B_MILLI + (B_MILLI * norm_len) // SCALE
    denom = tf_milli + (K1_MILLI * len_factor) // SCALE
    numer = tf_milli * (K1_MILLI + SCALE)
    return (idf_milli * (numer // max(1, denom))) // SCALE


def _rank_ids(scores: Mapping[str, int]) -> List[str]:
    return sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))


def _rrf_fuse(score_maps: Sequence[Mapping[str, int]], k: int = RRF_K) -> Dict[str, int]:
    fused: Dict[str, int] = {}
    scale_rrf = 1_000_000
    for scores in score_maps:
        ordered = _rank_ids(scores)
        prev_score = None
        cur_rank = 0
        for idx, cid in enumerate(ordered, start=1):
            sc = scores[cid]
            if prev_score is None or sc != prev_score:
                cur_rank = idx
                prev_score = sc
            fused[cid] = fused.get(cid, 0) + scale_rrf // (k + cur_rank)
    return fused


def score_candidates(
    query: str,
    candidates: Sequence[Mapping[str, object]],
    mode: str = "bm25f_prox_rrf",
    query_tags: Sequence[str] = (),
) -> List[Tuple[str, int]]:
    """Rank candidate dicts ({id, fields, body, tags}) deterministically."""
    if mode not in ("unigram_bm25", "bm25f_prox_rrf", "bm25f_prox_rrf_plus_tag"):
        raise ValueError(f"Unsupported mode: {mode}")
    if not candidates:
        return []

    q_tokens = tokenize(query)
    struct_lists: List[List[str]] = []
    body_lists: List[List[str]] = []
    combined_sets: List[set[str]] = []

    for cand in candidates:
        fields_obj = cand.get("fields", {})
        if isinstance(fields_obj, Mapping):
            field_text = " ".join(f"{k} {v}" for k, v in fields_obj.items())
        else:
            field_text = str(fields_obj)
        s_toks = tokenize(field_text)
        b_toks = tokenize(str(cand.get("body", "")))
        struct_lists.append(s_toks)
        body_lists.append(b_toks)
        combined_sets.append(set(b_toks) if mode == "unigram_bm25" else set(s_toks) | set(b_toks))

    idf = _idf_table(q_tokens, combined_sets)

    if mode == "unigram_bm25":
        avgdl = max(SCALE, sum(len(b) * SCALE for b in body_lists) // len(candidates))
        raw_scores: Dict[str, int] = {}
        for cand, b_toks in zip(candidates, body_lists):
            cid = str(cand["id"])
            counts = _count_tokens(b_toks)
            total = 0
            for term in q_tokens:
                total += _bm25_term(
                    counts.get(term, 0) * SCALE,
                    len(b_toks) * SCALE,
                    avgdl,
                    idf.get(term, SCALE),
                )
            raw_scores[cid] = total
        return [(cid, raw_scores[cid]) for cid in _rank_ids(raw_scores)]

    weighted_lengths = [
        len(s) * STRUCT_WEIGHT + len(b) * BODY_WEIGHT
        for s, b in zip(struct_lists, body_lists)
    ]
    avgdl_f = max(SCALE, sum(weighted_lengths) // len(candidates))

    bm25f_scores: Dict[str, int] = {}
    prox_scores: Dict[str, int] = {}
    tag_scores: Dict[str, int] = {}
    q_tag_set = {t.lower() for t in query_tags}

    for cand, s_toks, b_toks, wlen in zip(
        candidates, struct_lists, body_lists, weighted_lengths
    ):
        cid = str(cand["id"])
        s_counts = _count_tokens(s_toks)
        b_counts = _count_tokens(b_toks)
        f_total = 0
        for term in q_tokens:
            tf_w = s_counts.get(term, 0) * STRUCT_WEIGHT + b_counts.get(term, 0) * BODY_WEIGHT
            f_total += _bm25_term(tf_w, wlen, avgdl_f, idf.get(term, SCALE))
        bm25f_scores[cid] = f_total

        merged = s_toks + b_toks
        prox_scores[cid] = (
            _ordered_bigram_hits(q_tokens, s_toks) * BIGRAM_BONUS * 2
            + _ordered_bigram_hits(q_tokens, b_toks) * BIGRAM_BONUS
            + _min_span_bonus(q_tokens, merged)
        )

        raw_tags = cand.get("tags", ())
        c_tags = {str(t).lower() for t in raw_tags} if isinstance(raw_tags, Sequence) and not isinstance(raw_tags, str) else set()
        overlap = len(q_tag_set & c_tags)
        tag_scores[cid] = overlap * SCALE

    score_maps: List[Mapping[str, int]] = [bm25f_scores, prox_scores]
    if mode == "bm25f_prox_rrf_plus_tag" and q_tag_set:
        score_maps.append(tag_scores)

    fused = _rrf_fuse(score_maps, k=RRF_K)
    return [(cid, fused[cid]) for cid in _rank_ids(fused)]
