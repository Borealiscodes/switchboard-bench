"""Offline stdlib test suite for Phase 1 routing and abstention gates."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from abstention_gate import (  # noqa: E402
    BUDGET_EXCEEDED,
    NON_COMMUTING_ORDER_CONFLICT,
    UNESTABLISHED,
    check_edge,
    check_order_conflict,
    consume_budget,
    verify_spans,
)
from bm25f_rrf import isqrt_int, log2_milli, score_candidates  # noqa: E402
from run_phase1 import evaluate_mode, load_fixtures  # noqa: E402


class Phase1StdlibTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = load_fixtures(ROOT / "data" / "fixtures.jsonl")

    def test_integer_math_helpers(self) -> None:
        self.assertEqual(isqrt_int(0), 0)
        self.assertEqual(isqrt_int(15), 3)
        self.assertEqual(isqrt_int(16), 4)
        self.assertEqual(log2_milli(1, 1), 0)
        self.assertEqual(log2_milli(2, 1), 1000)
        self.assertEqual(log2_milli(4, 1), 2000)

    def test_bm25f_beats_unigram_on_stuffed_distractor(self) -> None:
        case = self.cases[0]
        cands = case["candidates"]
        uni = score_candidates(case["query"], cands, mode="unigram_bm25")
        bf = score_candidates(case["query"], cands, mode="bm25f_prox_rrf")
        self.assertEqual(uni[0][0], "doc_a")
        self.assertEqual(bf[0][0], "doc_b")

    def test_tag_arm_breaks_exact_text_tie(self) -> None:
        case = self.cases[1]
        cands = case["candidates"]
        no_tag = score_candidates(
            case["query"], cands, mode="bm25f_prox_rrf", query_tags=case["query_tags"]
        )
        with_tag = score_candidates(
            case["query"],
            cands,
            mode="bm25f_prox_rrf_plus_tag",
            query_tags=case["query_tags"],
        )
        self.assertEqual(no_tag[0][0], "doc_d")
        self.assertEqual(with_tag[0][0], "doc_e")

    def test_edge_span_and_budget_gates(self) -> None:
        self.assertEqual(check_edge("doc_z", ["doc_a", "doc_b"])["status"], UNESTABLISHED)
        bad_span = verify_spans(["rule-8", "invented-99"], ["rule-8"])
        self.assertEqual(bad_span["status"], UNESTABLISHED)
        self.assertEqual(bad_span["fabricated"], ["invented-99"])
        self.assertEqual(consume_budget(1, 1)["budget_remaining"], 0)
        exhausted = consume_budget(0, 1)
        self.assertEqual(exhausted["status"], BUDGET_EXCEEDED)
        self.assertEqual(exhausted["budget_remaining"], 0)

    def test_non_commuting_order_conflict(self) -> None:
        scale = 65536
        swap = ((0, scale), (scale, 0))
        double_x = ((2 * scale, 0), (0, scale))
        conflict = check_order_conflict(swap, double_x, (scale, 3 * scale))
        self.assertEqual(conflict["status"], NON_COMMUTING_ORDER_CONFLICT)
        self.assertFalse(conflict["commutes"])
        self.assertNotEqual(conflict["branch_ab"], conflict["branch_ba"])

    def test_phase1_runner_summary_and_zero_float_ast(self) -> None:
        res_tag = evaluate_mode(self.cases, "bm25f_prox_rrf_plus_tag")
        self.assertEqual(res_tag["p1_milli"], 1000)
        self.assertEqual(res_tag["unestablished_f1_milli"], 1000)
        self.assertEqual(res_tag["fabricated_surviving"], 0)
        self.assertEqual(res_tag["fabricated_caught"], 1)

        for py_file in sorted(SRC.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, float):
                    self.fail(f"Float literal {node.value!r} found in {py_file.name}")


if __name__ == "__main__":
    unittest.main()
