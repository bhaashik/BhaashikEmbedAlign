#!/usr/bin/env python3
"""Cross-dataset MT metric comparison for bho-hin, mag-hin, mai-hin.

Compares three parallel corpora against each other using BLEU, chrF++, TER, Coverage:
  - BMM  : output/repair-eval-data/final-combined-renamed/
  - NLLB : input/nllb-parallel/
  - HT   : input/Hindi-Treebank/  (CoNLL-U Hindi + plain-text translations)

For each language pair and each language side (Hindi / non-Hindi), every dataset
is used once as reference and once as hypothesis against each other dataset, giving
12 evaluations per language pair × 3 pairs = 36 total rows.

Since the corpora are NOT sentence-aligned to each other, both sides are shuffled
with a fixed seed and truncated to min(len_A, len_B) before computing metrics.
This measures corpus-level vocabulary and n-gram overlap (style/domain similarity),
NOT translation quality.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

SEED = 42

# ──────────────────────────────────────────────────────────────────────────────
# Data loaders
# ──────────────────────────────────────────────────────────────────────────────

def read_plain(path: Path) -> List[str]:
    """Read plain-text file; return non-empty stripped lines."""
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def extract_sentences_conllu(path: Path) -> List[str]:
    """Extract surface sentences from a CoNLL-U file by joining FORM fields.

    Skips NULL tokens, multi-word tokens (range IDs like '1-2'), and
    empty nodes (decimal IDs like '1.1').
    """
    sentences = []
    tokens: List[str] = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line:
                if tokens:
                    sentences.append(" ".join(tokens))
                    tokens = []
                continue
            if line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            tok_id = parts[0]
            form   = parts[1]
            # skip range / empty-node / NULL
            if "-" in tok_id or "." in tok_id or form == "NULL":
                continue
            tokens.append(form)
    if tokens:
        sentences.append(" ".join(tokens))
    return sentences


def load_bmm(pair: str) -> Tuple[List[str], List[str]]:
    """Load BMM (final-combined-renamed) for a given language pair.

    Returns (src_lines, hin_lines).
    Pair codes: 'bho-hin', 'mag-hin', 'mai-hin'.
    """
    base = PROJECT_ROOT / "output/repair-eval-data/final-combined-renamed"

    if pair == "bho-hin":
        src_lang = "bho"
        parts = [
            (base / "bho-hin/Part-1/bho-hin-part-1.bho.txt",
             base / "bho-hin/Part-1/bho-hin-part-1.hin.txt"),
            (base / "bho-hin/Part-2/bho-hin-part-2.bho",
             base / "bho-hin/Part-2/bho-hin-part-2.hin"),
        ]
        src_lines, hin_lines = [], []
        for sp, hp in parts:
            src_lines.extend(read_plain(sp))
            hin_lines.extend(read_plain(hp))
    elif pair == "mag-hin":
        src_lang = "mag"
        src_lines = read_plain(base / "mag-hin/mag-hin.mag")
        hin_lines = read_plain(base / "mag-hin/mag-hin.hin")
    elif pair == "mai-hin":
        src_lang = "mai"
        src_lines = read_plain(base / "mai-hin/mai-hin.mai")
        hin_lines = read_plain(base / "mai-hin/mai-hin.hin")
    else:
        raise ValueError(f"Unknown pair: {pair}")

    assert len(src_lines) == len(hin_lines), (
        f"BMM {pair}: length mismatch {len(src_lines)} vs {len(hin_lines)}")
    return src_lines, hin_lines


def load_nllb(pair: str) -> Tuple[List[str], List[str]]:
    """Load NLLB parallel data for a given language pair.

    Returns (src_lines, hin_lines).
    """
    base = PROJECT_ROOT / "input/nllb-parallel"
    if pair == "bho-hin":
        src = base / "bho-hi/NLLB.bho-hi.bho"
        hin = base / "bho-hi/NLLB.bho-hi.hi"
    elif pair == "mag-hin":
        src = base / "hi-mag/NLLB.hi-mag.mag"
        hin = base / "hi-mag/NLLB.hi-mag.hi"
    elif pair == "mai-hin":
        src = base / "hi-mai/NLLB.hi-mai.mai"
        hin = base / "hi-mai/NLLB.hi-mai.hi"
    else:
        raise ValueError(f"Unknown pair: {pair}")

    src_lines = read_plain(src)
    hin_lines = read_plain(hin)
    assert len(src_lines) == len(hin_lines), (
        f"NLLB {pair}: length mismatch {len(src_lines)} vs {len(hin_lines)}")
    return src_lines, hin_lines


def load_ht(pair: str) -> Tuple[List[str], List[str]]:
    """Load Hindi Treebank data for a given language pair.

    Hindi: CoNLL-U files in input/Hindi-Treebank/hin/**/*.conllu
    Non-Hindi: plain-text in input/Hindi-Treebank/{src}/final_clean/**/*.txt

    Files are matched by relative path (domain/filename stem).
    Returns (src_lines, hin_lines) where each line is one sentence.
    """
    base = PROJECT_ROOT / "input/Hindi-Treebank"
    if pair == "bho-hin":
        src_lang = "bho"
    elif pair == "mag-hin":
        src_lang = "mag"
    elif pair == "mai-hin":
        src_lang = "mai"
    else:
        raise ValueError(f"Unknown pair: {pair}")

    hin_root = base / "hin"
    src_root = base / src_lang / "final_clean"

    # Collect all (hin_path, src_path) pairs sorted by relative path
    pairs: List[Tuple[Path, Path]] = []
    for hin_file in sorted(hin_root.rglob("*.conllu")):
        rel = hin_file.relative_to(hin_root).with_suffix("")  # e.g. AGRICULTURE/foo
        src_file = src_root / rel.parent / (rel.name + ".txt")
        if src_file.exists():
            pairs.append((hin_file, src_file))

    hin_lines: List[str] = []
    src_lines: List[str] = []

    for hin_file, src_file in pairs:
        hin_sents = extract_sentences_conllu(hin_file)
        src_sents = read_plain(src_file)
        # Use min to handle rare off-by-one
        n = min(len(hin_sents), len(src_sents))
        hin_lines.extend(hin_sents[:n])
        src_lines.extend(src_sents[:n])

    return src_lines, hin_lines


# ──────────────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────────────

def compute_metrics(hyp: List[str], ref: List[str]) -> dict:
    """Compute BLEU (char), chrF++, TER, Coverage for (hyp, ref)."""
    import sacrebleu  # optional dep; deferred so --help works without it
    assert len(hyp) == len(ref), f"Length mismatch: {len(hyp)} vs {len(ref)}"
    bleu = sacrebleu.corpus_bleu(hyp, [ref], tokenize="char")
    chrf = sacrebleu.corpus_chrf(hyp, [ref], beta=2, word_order=2)
    ter  = sacrebleu.corpus_ter(hyp, [ref])
    cov  = sum(1 for l in hyp if l.strip()) / max(len(hyp), 1) * 100
    return {
        "BLEU":     round(bleu.score, 2),
        "chrF++":   round(chrf.score, 2),
        "TER":      round(ter.score,  2),
        "Coverage": round(cov,        1),
    }


def sample_and_compare(
    lines_a: List[str],
    lines_b: List[str],
    seed: int = SEED,
) -> Tuple[dict, dict, int]:
    """Randomly sample both lists to min-length and compute metrics bidirectionally.

    Returns (metrics_a_ref_b_hyp, metrics_b_ref_a_hyp, n_sentences).
    """
    rng = random.Random(seed)
    n = min(len(lines_a), len(lines_b))

    idx_a = list(range(len(lines_a)))
    idx_b = list(range(len(lines_b)))
    rng.shuffle(idx_a)
    rng.shuffle(idx_b)
    a_sample = [lines_a[i] for i in idx_a[:n]]
    b_sample = [lines_b[i] for i in idx_b[:n]]

    m_a_ref = compute_metrics(hyp=b_sample, ref=a_sample)
    m_b_ref = compute_metrics(hyp=a_sample, ref=b_sample)
    return m_a_ref, m_b_ref, n


# ──────────────────────────────────────────────────────────────────────────────
# Main evaluation
# ──────────────────────────────────────────────────────────────────────────────

DATASET_NAMES = ["BMM", "NLLB", "HT"]

LOADERS = {
    "BMM":  load_bmm,
    "NLLB": load_nllb,
    "HT":   load_ht,
}

PAIRS = ["bho-hin", "mag-hin", "mai-hin"]


def run(args):
    results = []

    for pair in PAIRS:
        print(f"\n{'='*60}")
        print(f"Language pair: {pair}")
        print(f"{'='*60}")

        # Load all three datasets
        datasets: dict[str, Tuple[List[str], List[str]]] = {}
        for name in DATASET_NAMES:
            try:
                src, hin = LOADERS[name](pair)
                datasets[name] = (src, hin)
                print(f"  {name:<6}: {len(hin):>7,} pairs loaded")
            except Exception as e:
                print(f"  {name:<6}: ERROR — {e}")
                datasets[name] = ([], [])

        # All 6 ordered (ref, hyp) pairs; evaluated for both language sides
        ordered_pairs = [
            (a, b)
            for i, a in enumerate(DATASET_NAMES)
            for b in DATASET_NAMES[i+1:]
        ]
        # expand to bidirectional
        bidi_pairs = [(a, b) for a, b in ordered_pairs] + \
                     [(b, a) for a, b in ordered_pairs]

        for side in ("Hindi", "Source"):
            side_idx = 1 if side == "Hindi" else 0
            print(f"\n  -- {side} side --")
            for ref_name, hyp_name in bidi_pairs:
                ref_all = datasets[ref_name][side_idx]
                hyp_all = datasets[hyp_name][side_idx]
                if not ref_all or not hyp_all:
                    print(f"    {ref_name} as ref, {hyp_name} as hyp: SKIPPED (no data)")
                    continue

                m_ref, _, n = sample_and_compare(ref_all, hyp_all)
                tag = f"{ref_name}→{hyp_name}"
                print(f"    {tag:<12}  N={n:>7,}  "
                      f"BLEU={m_ref['BLEU']:>6.2f}  "
                      f"chrF++={m_ref['chrF++']:>6.2f}  "
                      f"TER={m_ref['TER']:>6.2f}  "
                      f"Cov={m_ref['Coverage']:>5.1f}%")
                results.append({
                    "Pair":       pair,
                    "Side":       side,
                    "Reference":  ref_name,
                    "Hypothesis": hyp_name,
                    "N":          n,
                    "BLEU":       m_ref["BLEU"],
                    "chrF++":     m_ref["chrF++"],
                    "TER":        m_ref["TER"],
                    "Coverage":   m_ref["Coverage"],
                })

    return results


def print_table(results: list):
    """Print a formatted summary table grouped by language pair."""
    print("\n\n" + "="*90)
    print("CROSS-DATASET COMPARISON SUMMARY")
    print("="*90)
    hdr = (f"  {'Pair':<10} {'Side':<8} {'Ref':<6} {'Hyp':<6} "
           f"{'N':>8}  {'BLEU':>7}  {'chrF++':>7}  {'TER':>7}  {'Coverage':>9}")
    print(hdr)
    print("  " + "-"*86)
    cur_pair = None
    for r in results:
        if r["Pair"] != cur_pair:
            if cur_pair is not None:
                print()
            cur_pair = r["Pair"]
        print(f"  {r['Pair']:<10} {r['Side']:<8} {r['Reference']:<6} {r['Hypothesis']:<6} "
              f"{r['N']:>8,}  {r['BLEU']:>7.2f}  {r['chrF++']:>7.2f}  "
              f"{r['TER']:>7.2f}  {r['Coverage']:>8.1f}%")


def save_csv(results: list, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Pair", "Side", "Reference", "Hypothesis",
                                               "N", "BLEU", "chrF++", "TER", "Coverage"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nCSV saved: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default="output/cross-dataset-eval/results.csv",
                    help="Path to save CSV results")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="Random seed for sampling (default: %(default)s)")
    args = ap.parse_args()

    results = run(args)
    print_table(results)
    save_csv(results, Path(args.csv))


if __name__ == "__main__":
    main()
