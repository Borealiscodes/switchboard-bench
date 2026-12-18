"""Manual CI comparison: Qwen2.5-0.5B-Instruct (FP32, INT8, post-hoc ternary) vs BM25F+RRF."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from abstention_gate import UNESTABLISHED  # noqa: E402
from bm25f_rrf import SCALE  # noqa: E402
from run_phase1 import evaluate_mode, f1_milli, load_fixtures  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def build_prompt(case: Dict[str, object], labels: Sequence[str]) -> str:
    lines = [
        "Select the single matching option label, or UNESTABLISHED if none match.",
        f"Query: {case['query']}",
        "Options:",
    ]
    for label, cand in zip(labels, case["candidates"]):  # type: ignore[arg-type]
        fields = cand.get("fields", {})
        title = fields.get("title", "") if isinstance(fields, dict) else str(fields)
        lines.append(f"{label}: {title} | {cand.get('body', '')}")
    abstain_label = chr(ord("A") + len(labels))
    lines.append(f"{abstain_label}: {UNESTABLISHED} (no option matches the query)")
    lines.append("Answer:")
    return "\n".join(lines)


def apply_posthoc_ternary(model: object) -> None:
    """Absmean ternary quantization {-s, 0, +s} on 2D Linear weights (no QAT)."""
    import torch

    with torch.no_grad():
        for module in model.modules():  # type: ignore[attr-defined]
            if isinstance(module, torch.nn.Linear):
                w = module.weight.data
                scale = w.abs().mean().clamp_min(1e-8)
                q = (w / scale).round().clamp(-1, 1)
                module.weight.data.copy_(q * scale)


def score_label_logprob(
    model: object, tokenizer: object, prompt: str, option: str
) -> float:
    import torch

    prefix_ids = tokenizer.encode(prompt, add_special_tokens=False)  # type: ignore[attr-defined]
    option_ids = tokenizer.encode(" " + option, add_special_tokens=False)  # type: ignore[attr-defined]
    full_ids = torch.tensor([prefix_ids + option_ids], dtype=torch.long)
    with torch.no_grad():
        logits = model(full_ids).logits[0]  # type: ignore[operator]
    log_probs = torch.log_softmax(logits, dim=-1)
    start = len(prefix_ids) - 1
    total = 0.0
    for offset, tok_id in enumerate(option_ids):
        total += float(log_probs[start + offset, tok_id].item())
    return total


def eval_torch_arm(
    arm_name: str,
    model: object,
    tokenizer: object,
    cases: Sequence[Dict[str, object]],
) -> Dict[str, object]:
    p1_hits = 0
    tp = fp = fn = 0
    details: List[Dict[str, object]] = []
    t0 = time.perf_counter()

    for case in cases:
        cands = list(case["candidates"])  # type: ignore[arg-type]
        labels = [chr(ord("A") + idx) for idx in range(len(cands))]
        id_by_label = {label: str(c["id"]) for label, c in zip(labels, cands)}
        prompt = build_prompt(case, labels)

        abstain_label = chr(ord("A") + len(labels))
        options = labels + [abstain_label]
        best_opt = max(
            options, key=lambda opt: score_label_logprob(model, tokenizer, prompt, opt)
        )
        selected = UNESTABLISHED if best_opt == abstain_label else id_by_label[best_opt]
        expected = str(case["expected"])

        if selected == expected:
            p1_hits += 1
        if expected == UNESTABLISHED:
            if selected == UNESTABLISHED:
                tp += 1
            else:
                fp += 1
        elif selected == UNESTABLISHED:
            fn += 1

        details.append(
            {"case_id": case["case_id"], "expected": expected, "selected": selected}
        )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    total = max(1, len(cases))
    return {
        "mode": arm_name,
        "cases": len(cases),
        "p1_milli": (p1_hits * SCALE) // total,
        "unestablished_f1_milli": f1_milli(tp, fp, fn),
        "elapsed_ms": elapsed_ms,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fixtures",
        type=Path,
        nargs="+",
        default=[
            ROOT / "data" / "fixtures.jsonl",
            ROOT / "data" / "paraphrase_fixtures.jsonl",
        ],
    )
    parser.add_argument("--model", default=MODEL_ID)
    args = parser.parse_args()

    cases: List[Dict[str, object]] = []
    for path in args.fixtures:
        cases.extend(load_fixtures(path))

    lexical = evaluate_mode(cases, "bm25f_prox_rrf")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    fp32_model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32
    ).eval()

    results = [
        lexical,
        eval_torch_arm("qwen05b_fp32", fp32_model, tokenizer, cases),
    ]

    int8_model = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(fp32_model), {torch.nn.Linear}, dtype=torch.qint8
    )
    results.append(eval_torch_arm("qwen05b_int8", int8_model, tokenizer, cases))
    del int8_model

    apply_posthoc_ternary(fp32_model)
    results.append(
        eval_torch_arm("qwen05b_ternary_ptq", fp32_model, tokenizer, cases)
    )

    print(json.dumps({"model": args.model, "results": results}, indent=2))


if __name__ == "__main__":
    main()
