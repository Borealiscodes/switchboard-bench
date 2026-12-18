"""Deterministic ID/span abstention gate, step budgets, and 2x2 order checks."""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

UNESTABLISHED = "UNESTABLISHED"
BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
NON_COMMUTING_ORDER_CONFLICT = "NON_COMMUTING_ORDER_CONFLICT"

Mat2 = Tuple[Tuple[int, int], Tuple[int, int]]
Vec2 = Tuple[int, int]


def check_edge(candidate_id: str, allowed_ids: Iterable[str]) -> Dict[str, object]:
    """Accept only an ID present in the current adjacency list."""
    allowed: Set[str] = {str(item) for item in allowed_ids}
    if candidate_id in allowed:
        return {"status": "OK", "selected": candidate_id, "reason": None}
    return {
        "status": UNESTABLISHED,
        "selected": UNESTABLISHED,
        "reason": "CANDIDATE_NOT_IN_ADJACENCY",
    }


def verify_spans(
    emitted_entities: Iterable[str],
    source_entities: Iterable[str],
    min_recall_milli: int = 1,
) -> Dict[str, object]:
    """Enforce |E_out \\ E_src| == 0 and integer witness recall >= min_recall_milli."""
    e_src: Set[str] = {str(x).strip() for x in source_entities if str(x).strip()}
    e_out: Set[str] = {str(x).strip() for x in emitted_entities if str(x).strip()}
    fabricated: List[str] = sorted(e_out - e_src)
    matched: List[str] = sorted(e_out & e_src)
    recall_milli = (len(matched) * 1000) // len(e_src) if e_src else 0

    if fabricated:
        return {
            "status": UNESTABLISHED,
            "recall_milli": recall_milli,
            "fabricated": fabricated,
            "matched": matched,
            "reason": "FABRICATED_ENTITY",
        }
    if e_src and recall_milli < min_recall_milli:
        return {
            "status": UNESTABLISHED,
            "recall_milli": recall_milli,
            "fabricated": [],
            "matched": matched,
            "reason": "RECALL_BELOW_THRESHOLD",
        }
    return {
        "status": "OK",
        "recall_milli": recall_milli,
        "fabricated": [],
        "matched": matched,
        "reason": None,
    }


def consume_budget(budget_remaining: int, steps: int = 1) -> Dict[str, object]:
    """Decrement integer hop budget or halt cleanly on exhaustion."""
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if budget_remaining < steps:
        return {
            "status": BUDGET_EXCEEDED,
            "budget_remaining": 0,
            "reason": BUDGET_EXCEEDED,
        }
    return {
        "status": "OK",
        "budget_remaining": budget_remaining - steps,
        "reason": None,
    }


def _mat_mul_2x2(a: Mat2, b: Mat2) -> Mat2:
    return (
        (
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ),
        (
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ),
    )


def _mat_vec_2x2(m: Mat2, v: Vec2) -> Vec2:
    return (
        m[0][0] * v[0] + m[0][1] * v[1],
        m[1][0] * v[0] + m[1][1] * v[1],
    )


def check_order_conflict(rule_a: Mat2, rule_b: Mat2, state: Vec2) -> Dict[str, object]:
    """Evaluate [A, B] = AB - BA in exact integers; keep both branches on conflict."""
    ab = _mat_mul_2x2(rule_a, rule_b)
    ba = _mat_mul_2x2(rule_b, rule_a)
    commutator: Mat2 = (
        (ab[0][0] - ba[0][0], ab[0][1] - ba[0][1]),
        (ab[1][0] - ba[1][0], ab[1][1] - ba[1][1]),
    )
    branch_ab = _mat_vec_2x2(rule_b, _mat_vec_2x2(rule_a, state))
    branch_ba = _mat_vec_2x2(rule_a, _mat_vec_2x2(rule_b, state))
    is_zero = all(cell == 0 for row in commutator for cell in row)
    if is_zero:
        return {
            "status": "OK",
            "commutes": True,
            "branch_ab": branch_ab,
            "branch_ba": branch_ba,
            "reason": None,
        }
    return {
        "status": NON_COMMUTING_ORDER_CONFLICT,
        "commutes": False,
        "branch_ab": branch_ab,
        "branch_ba": branch_ba,
        "reason": NON_COMMUTING_ORDER_CONFLICT,
    }


def gate_route(
    ranked: Sequence[Tuple[str, int]],
    allowed_ids: Iterable[str],
    min_top_score: int,
    source_entities: Mapping[str, Sequence[str]],
    emitted_entities: Sequence[str],
) -> Dict[str, object]:
    """Select top ranked candidate only if score, adjacency, and spans all hold."""
    if not ranked or ranked[0][1] < min_top_score:
        return {
            "status": UNESTABLISHED,
            "selected": UNESTABLISHED,
            "reason": "LOW_SCORE",
        }
    top_id, top_score = ranked[0]
    edge = check_edge(top_id, allowed_ids)
    if edge["status"] != "OK":
        return edge
    spans = verify_spans(emitted_entities, source_entities.get(top_id, ()))
    if spans["status"] != "OK":
        return {
            "status": UNESTABLISHED,
            "selected": UNESTABLISHED,
            "reason": spans["reason"],
            "fabricated": spans["fabricated"],
        }
    return {
        "status": "OK",
        "selected": top_id,
        "score": top_score,
        "recall_milli": spans["recall_milli"],
        "reason": None,
    }
