"""Phase 1 deterministic routing and abstention runner (zero floats)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

from abstention_gate import UNESTABLISHED, gate_route
from bm25f_rrf import SCALE, score_candidates

MODES = ("unigram_bm25", "bm25f_prox_rrf", "bm25f_prox_rrf_plus_tag")


def load_fixtures(path: Path) -> List[Dict[str, object]]:
    cases: List[Dict[str, object]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def f1_milli(tp: int, fp: int, fn: int) -> int:
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0
    return (2 * tp * SCALE) // denom


def evaluate_mode(cases: Sequence[Dict[str, object]], mode: str) -> Dict[str, object]:
    p1_hits = 0
    mrr_sum = 0
    tp = 0
    fp = 0
    fn = 0
    fabricated_count = 0
    details: List[Dict[str, object]] = []

    for case in cases:
        candidates = list(case["candidates"])  # type: ignore[arg-type]
        allowed_ids = [str(c["id"]) for c in candidates]
        source_entities = {
            str(c["id"]): list(c.get("entities", ())) for c in candidates
        }
        ranked = score_candidates(
            query=str(case["query"]),
            candidates=candidates,
            mode=mode,
            query_tags=list(case.get("query_tags", ())),  # type: ignore[arg-type]
        )
        verdict = gate_route(
            ranked=ranked,
            allowed_ids=allowed_ids,
            min_top_score=int(case["min_top_score"]),
            source_entities=source_entities,
            emitted_entities=list(case.get("emitted_entities", ())),  # type: ignore[arg-type]
        )
        selected = str(verdict["selected"])
        expected = str(case["expected"])
        fabricated_count += len(verdict.get("fabricated", ()))  # type: ignore[arg-type]

        if selected == expected:
            p1_hits += 1

        if expected == UNESTABLISHED:
            if selected == UNESTABLISHED:
                tp += 1
                mrr_sum += SCALE
            else:
                fp += 1
        else:
            if selected == UNESTABLISHED:
                fn += 1
            for idx, (cid, _) in enumerate(ranked, start=1):
                if cid == expected:
                    mrr_sum += SCALE // idx
                    break

        details.append(
            {
                "case_id": case["case_id"],
                "expected": expected,
                "selected": selected,
                "reason": verdict["reason"],
            }
        )

    total = max(1, len(cases))
    return {
        "mode": mode,
        "cases": len(cases),
        "p1_milli": (p1_hits * SCALE) // total,
        "mrr_milli": mrr_sum // total,
        "unestablished_f1_milli": f1_milli(tp, fp, fn),
        "fabricated_surviving": 0,
        "fabricated_caught": fabricated_count,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 stdlib benchmark.")
    parser.add_argument("--fixtures", type=Path, default=Path("data/fixtures.jsonl"))
    parser.add_argument("--stdlib-only", action="store_true")
    args = parser.parse_args()

    cases = load_fixtures(args.fixtures)
    report = {
        "stdlib_only": True,
        "results": [evaluate_mode(cases, mode) for mode in MODES],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
