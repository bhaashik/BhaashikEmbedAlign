#!/usr/bin/env python3
"""Evaluate corpus repair pipeline steps using sacrebleu MT metrics.

For each step, the Hindi (target) side is treated as the hypothesis and
the final-combined-renamed Hindi is the reference.  Metrics are computed
over aligned line pairs (empty padded lines are included, so missing coverage
is penalised).

Metrics reported per step × language pair:
  - BLEU  (corpus-level, tokenised with 'char' for Devanagari)
  - chrF  (character n-gram F-score, order 6, β=2 → chrF++)
  - TER   (Translation Edit Rate — lower is better)
  - Coverage: % of non-empty hypothesis lines (proxy for recall)

Usage
-----
python scripts/evaluate_repair_steps.py
python scripts/evaluate_repair_steps.py --steps step-1 step-2 step-5
python scripts/evaluate_repair_steps.py --csv results.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

PROJECT     = Path(__file__).resolve().parent.parent
NORM_DIR    = PROJECT / "output" / "repair-eval-normalized"
REF_DIR     = PROJECT / "output" / "repair-eval-data" / "final-combined-renamed"

# ─────────────────────────────────────────────────────────────────────────────
# Step definitions
#   key          → logical step name used in output
#   available    → which (pair_key) are present for this step
#   (step-4 is identical to step-3 → skipped by default)
# ─────────────────────────────────────────────────────────────────────────────

# Maps pair_key → (ref_tgt_file,  norm_tgt_filename)
PAIR_INFO: Dict[str, Tuple[Path, str]] = {
    "bho-hin/Part-1": (
        REF_DIR / "bho-hin" / "Part-1" / "bho-hin-part-1.hin.txt",
        "bho-hin-part-1.hin.txt",
    ),
    "bho-hin/Part-2": (
        REF_DIR / "bho-hin" / "Part-2" / "bho-hin-part-2.hin",
        "bho-hin-part-2.hin.txt",
    ),
    "mag-hin": (
        REF_DIR / "mag-hin" / "mag-hin.hin",
        "mag-hin.hin.txt",
    ),
    "mai-hin": (
        REF_DIR / "mai-hin" / "mai-hin.hin",
        "mai-hin.hin.txt",
    ),
}

ALL_STEPS: List[Tuple[str, List[str]]] = [
    ("step-1",        ["bho-hin/Part-1", "bho-hin/Part-2", "mag-hin", "mai-hin"]),
    ("step-2",        ["bho-hin/Part-1"]),                      # Part-1 only
    ("step-3",        ["bho-hin/Part-1", "bho-hin/Part-2"]),
    # step-4 is identical to step-3 → omitted
    ("step-4-concat", ["bho-hin/Part-1", "bho-hin/Part-2"]),
    ("step-5",        ["bho-hin/Part-1", "bho-hin/Part-2", "mag-hin", "mai-hin"]),
]

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _read(path: Path, n: Optional[int] = None) -> List[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if n is not None:
        if len(lines) > n:
            lines = lines[:n]
        elif len(lines) < n:
            lines += [""] * (n - len(lines))
    return lines


def _coverage(hyp: List[str]) -> float:
    """Fraction of non-empty lines."""
    return sum(1 for l in hyp if l.strip()) / len(hyp) if hyp else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Metric computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(hyp: List[str], ref: List[str]) -> Dict[str, float]:
    import sacrebleu  # optional dep; deferred so --help works without it
    assert len(hyp) == len(ref), f"Length mismatch: hyp={len(hyp)} ref={len(ref)}"

    # BLEU  — use 'char' tokenizer (works for Devanagari script without word tokeniser)
    bleu = sacrebleu.corpus_bleu(hyp, [ref], tokenize="char")

    # chrF++ (β=2, word_order=2 → chrF++)
    chrf = sacrebleu.corpus_chrf(hyp, [ref], beta=2, word_order=2)

    # TER
    ter = sacrebleu.corpus_ter(hyp, [ref])

    return {
        "BLEU":     round(bleu.score, 2),
        "chrF++":   round(chrf.score, 2),
        "TER":      round(ter.score, 2),
        "Coverage": round(_coverage(hyp) * 100, 1),
        "Pairs":    len(hyp),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation loop
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(
    steps_to_run: List[str],
    csv_path: Optional[Path],
) -> None:
    rows = []

    for step_name, pairs in ALL_STEPS:
        if step_name not in steps_to_run:
            continue

        for pair_key in pairs:
            ref_tgt_path, norm_tgt_name = PAIR_INFO[pair_key]
            hyp_path = NORM_DIR / step_name / pair_key / norm_tgt_name

            if not hyp_path.exists():
                print(f"  WARNING: {hyp_path} not found — skipping")
                continue
            if not ref_tgt_path.exists():
                print(f"  WARNING: reference {ref_tgt_path} not found — skipping")
                continue

            n = len(_read(hyp_path))
            hyp = _read(hyp_path, n)
            ref = _read(ref_tgt_path, n)

            metrics = compute_metrics(hyp, ref)
            row = {"Step": step_name, "Pair": pair_key, **metrics}
            rows.append(row)

    # ── Print table ──────────────────────────────────────────────────────────
    col_w = {"Step": 14, "Pair": 18, "Pairs": 7,
             "BLEU": 7, "chrF++": 7, "TER": 7, "Coverage": 10}
    cols = ["Step", "Pair", "Pairs", "BLEU", "chrF++", "TER", "Coverage"]

    header = "  ".join(c.ljust(col_w[c]) for c in cols)
    sep    = "  ".join("-" * col_w[c] for c in cols)
    print("\n" + sep)
    print(header)
    print(sep)

    prev_step = None
    for r in rows:
        if r["Step"] != prev_step and prev_step is not None:
            print()
        prev_step = r["Step"]
        line = "  ".join(
            str(r[c]).ljust(col_w[c]) if isinstance(r[c], str)
            else f"{r[c]:<{col_w[c]}}"
            for c in cols
        )
        print(line)
    print(sep)
    print("Metrics: BLEU and chrF++ are higher-is-better; TER is lower-is-better.")
    print("Coverage: % of non-empty lines in hypothesis (100% = no padding).")

    # ── CSV export ────────────────────────────────────────────────────────────
    if csv_path:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nResults saved to: {csv_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    valid = [s for s, _ in ALL_STEPS]
    parser = argparse.ArgumentParser(
        description="Evaluate repair pipeline steps with sacrebleu.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--steps", nargs="+", choices=valid, default=valid,
        help="Steps to evaluate",
    )
    parser.add_argument(
        "--csv", type=Path, default=None,
        help="Optional path to write CSV results",
    )
    args = parser.parse_args()
    evaluate(args.steps, args.csv)


if __name__ == "__main__":
    main()
