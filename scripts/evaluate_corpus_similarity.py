#!/usr/bin/env python3
"""Embedding-based corpus similarity: within-pair and across-pair.

For each corpus (BMM / NLLB / HT) × language pair (bho-hin / mag-hin / mai-hin)
× language side (Hindi / Source) we compute four similarity scores:

  1. CosSim   — cosine similarity of corpus centroids (mean sentence vectors)
  2. TokJacc  — Jaccard similarity of word-type vocabularies
  3. ChrJacc  — Jaccard similarity of character-trigram type sets
  4. ChrJSD   — 1 − √(JSD/ln2)  (Jensen-Shannon similarity on char-trigram distributions)

WITHIN-PAIR:  same language pair, different datasets (e.g. bho-hin BMM ↔ bho-hin NLLB)
ACROSS-PAIR:  same dataset, different language pairs (e.g. bho-hin BMM ↔ mag-hin BMM)

Hypothesis: within-pair similarity >> across-pair similarity,
because corpora in the same language pair share the same source and target languages.

Embedding strategy
──────────────────
• Source side, within-pair: cosine between centroids in the native source embedding space.
• Source side, across-pair: both source centroids are mapped to Hindi space via their
  respective Procrustes matrices (W: src → hin), making them comparable.
• Hindi side: one shared Hindi model (bho-hin's fasttext.hi.bin) is used for all pairs
  as the common embedding space; text metrics need no model.

FastText models (200-dim skip-gram, native fasttext library):
  models/bilingual/{pair}/fasttext.{src}.bin
  models/bilingual/{pair}/fasttext.hi.bin
  models/bilingual/{pair}/procrustes.{src}-hi.npz
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import fasttext  # native fasttext library (0.9.3)

# ──────────────────────────────────────────────────────────────────────────────
# Data loaders
# ──────────────────────────────────────────────────────────────────────────────

def read_plain(path: Path) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def extract_sentences_conllu(path: Path) -> List[str]:
    sentences, tokens = [], []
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
            tok_id, form = parts[0], parts[1]
            if "-" in tok_id or "." in tok_id or form == "NULL":
                continue
            tokens.append(form)
    if tokens:
        sentences.append(" ".join(tokens))
    return sentences


def load_bmm(pair: str) -> Tuple[List[str], List[str]]:
    base = PROJECT_ROOT / "output/repair-eval-data/final-combined-renamed"
    if pair == "bho-hin":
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
        src_lines = read_plain(base / "mag-hin/mag-hin.mag")
        hin_lines = read_plain(base / "mag-hin/mag-hin.hin")
    elif pair == "mai-hin":
        src_lines = read_plain(base / "mai-hin/mai-hin.mai")
        hin_lines = read_plain(base / "mai-hin/mai-hin.hin")
    else:
        raise ValueError(f"Unknown pair: {pair}")
    assert len(src_lines) == len(hin_lines)
    return src_lines, hin_lines


def load_nllb(pair: str) -> Tuple[List[str], List[str]]:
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
    src_lines, hin_lines = read_plain(src), read_plain(hin)
    assert len(src_lines) == len(hin_lines)
    return src_lines, hin_lines


def load_ht(pair: str) -> Tuple[List[str], List[str]]:
    base = PROJECT_ROOT / "input/Hindi-Treebank"
    src_lang = pair.split("-")[0]
    hin_root = base / "hin"
    src_root = base / src_lang / "final_clean"
    file_pairs: List[Tuple[Path, Path]] = []
    for hin_file in sorted(hin_root.rglob("*.conllu")):
        rel = hin_file.relative_to(hin_root).with_suffix("")
        src_file = src_root / rel.parent / (rel.name + ".txt")
        if src_file.exists():
            file_pairs.append((hin_file, src_file))
    hin_lines, src_lines = [], []
    for hin_file, src_file in file_pairs:
        hin_sents = extract_sentences_conllu(hin_file)
        src_sents = read_plain(src_file)
        n = min(len(hin_sents), len(src_sents))
        hin_lines.extend(hin_sents[:n])
        src_lines.extend(src_sents[:n])
    return src_lines, hin_lines


# ──────────────────────────────────────────────────────────────────────────────
# Model / mapping cache and paths
# ──────────────────────────────────────────────────────────────────────────────

_FT_CACHE:   Dict[str, object]    = {}
_MAP_CACHE:  Dict[str, dict]      = {}

PAIR_META = {
    "bho-hin": {
        "src_lang": "bho",
        "src_model": PROJECT_ROOT / "models/bilingual/bho-hin/fasttext.bho.bin",
        "hin_model": PROJECT_ROOT / "models/bilingual/bho-hin/fasttext.hi.bin",
        "mapping":   PROJECT_ROOT / "models/bilingual/bho-hin/procrustes.bho-hi.npz",
    },
    "mag-hin": {
        "src_lang": "mag",
        "src_model": PROJECT_ROOT / "models/bilingual/mag-hin/fasttext.mag.bin",
        "hin_model": PROJECT_ROOT / "models/bilingual/mag-hin/fasttext.hi.bin",
        "mapping":   PROJECT_ROOT / "models/bilingual/mag-hin/procrustes.mag-hi.npz",
    },
    "mai-hin": {
        "src_lang": "mai",
        "src_model": PROJECT_ROOT / "models/bilingual/mai-hin/fasttext.mai.bin",
        "hin_model": PROJECT_ROOT / "models/bilingual/mai-hin/fasttext.hi.bin",
        "mapping":   PROJECT_ROOT / "models/bilingual/mai-hin/procrustes.mai-hi.npz",
    },
}

# Common Hindi model for across-pair Hindi comparisons (all Hindi models are
# trained on NLLB Hindi; we use bho-hin's as the single reference space).
COMMON_HIN_MODEL_PATH = PROJECT_ROOT / "models/bilingual/bho-hin/fasttext.hi.bin"

LOADERS = {"BMM": load_bmm, "NLLB": load_nllb, "HT": load_ht}
DATASET_NAMES = ["BMM", "NLLB", "HT"]
PAIRS = ["bho-hin", "mag-hin", "mai-hin"]


def load_ft(path: Path):
    key = str(path)
    if key not in _FT_CACHE:
        print(f"    Loading: {path.name} ...", flush=True)
        _FT_CACHE[key] = fasttext.load_model(str(path))
    return _FT_CACHE[key]


def load_procrustes(path: Path) -> dict:
    """Load saved OrthogonalMapper npz → dict with mapping_matrix, source_mean, target_mean."""
    key = str(path)
    if key not in _MAP_CACHE:
        data = np.load(str(path))
        _MAP_CACHE[key] = {
            "W":    data["mapping_matrix"],   # (d, d)
            "s_mu": data["source_mean"],       # (d,)
            "t_mu": data["target_mean"],       # (d,)
        }
    return _MAP_CACHE[key]


def procrustes_map(vec: np.ndarray, mapping: dict) -> np.ndarray:
    """Apply OrthogonalMapper: center → rotate → recenter in target space."""
    return (vec - mapping["s_mu"]) @ mapping["W"] + mapping["t_mu"]


# ──────────────────────────────────────────────────────────────────────────────
# Similarity metrics
# ──────────────────────────────────────────────────────────────────────────────

def corpus_centroid(model, sentences: List[str]) -> np.ndarray:
    vecs = np.array([model.get_sentence_vector(s) for s in sentences])
    return vecs.mean(axis=0)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0


def token_jaccard(corpus_a: List[str], corpus_b: List[str]) -> float:
    va = set(tok for s in corpus_a for tok in s.split())
    vb = set(tok for s in corpus_b for tok in s.split())
    if not va and not vb:
        return 1.0
    return len(va & vb) / len(va | vb)


def char_ngram_set(lines: List[str], n: int = 3) -> set:
    ng = set()
    for line in lines:
        for i in range(len(line) - n + 1):
            ng.add(line[i:i+n])
    return ng


def char_ngram_jaccard(corpus_a: List[str], corpus_b: List[str], n: int = 3) -> float:
    sa = char_ngram_set(corpus_a, n)
    sb = char_ngram_set(corpus_b, n)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def char_ngram_jsd_sim(corpus_a: List[str], corpus_b: List[str], n: int = 3) -> float:
    """Jensen-Shannon similarity: 1 − √(JSD / ln2), in [0, 1]."""
    def freqs(lines):
        cnt: Counter = Counter()
        for line in lines:
            for i in range(len(line) - n + 1):
                cnt[line[i:i+n]] += 1
        total = sum(cnt.values())
        return {k: v / total for k, v in cnt.items()} if total else {}

    p, q = freqs(corpus_a), freqs(corpus_b)
    vocab = set(p) | set(q)
    if not vocab:
        return 1.0
    pv = np.array([p.get(k, 0.0) for k in vocab])
    qv = np.array([q.get(k, 0.0) for k in vocab])
    mv = 0.5 * (pv + qv)

    def kl(a, m):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / m[mask])))

    jsd = 0.5 * kl(pv, mv) + 0.5 * kl(qv, mv)
    return round(float(1.0 - (jsd / np.log(2)) ** 0.5), 4)


def compute_all_metrics(
    lines_a: List[str],
    lines_b: List[str],
    cent_a: np.ndarray,
    cent_b: np.ndarray,
) -> dict:
    return {
        "CosSim":  round(cosine_sim(cent_a, cent_b), 4),
        "TokJacc": round(token_jaccard(lines_a, lines_b), 4),
        "ChrJacc": round(char_ngram_jaccard(lines_a, lines_b), 4),
        "ChrJSD":  char_ngram_jsd_sim(lines_a, lines_b),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Pre-computation: centroids for every (pair, dataset, side)
# ──────────────────────────────────────────────────────────────────────────────

def precompute(pairs: List[str], datasets: List[str]) -> dict:
    """
    Returns nested dict:
      data[pair][dataset] = {
          "src_lines": [...],
          "hin_lines": [...],
          "src_cent_native": ndarray,   # in source embedding space
          "src_cent_hindi":  ndarray,   # mapped to Hindi space via Procrustes
          "hin_cent_native": ndarray,   # in pair's own Hindi embedding space
          "hin_cent_common": ndarray,   # re-embedded with the common Hindi model
      }
    """
    common_hin_model = load_ft(COMMON_HIN_MODEL_PATH)
    data: dict = {}

    for pair in pairs:
        meta    = PAIR_META[pair]
        src_ft  = load_ft(meta["src_model"])
        hin_ft  = load_ft(meta["hin_model"])
        mapping = load_procrustes(meta["mapping"])
        data[pair] = {}

        for ds in datasets:
            try:
                src_lines, hin_lines = LOADERS[ds](pair)
            except Exception as e:
                print(f"    [{pair}][{ds}] load error: {e}")
                data[pair][ds] = None
                continue

            print(f"    [{pair}][{ds}] {len(src_lines):,} pairs — computing centroids ...",
                  flush=True)

            src_cent_native = corpus_centroid(src_ft, src_lines)
            src_cent_hindi  = procrustes_map(src_cent_native, mapping)
            hin_cent_native = corpus_centroid(hin_ft, hin_lines)
            hin_cent_common = corpus_centroid(common_hin_model, hin_lines)

            data[pair][ds] = {
                "src_lines":       src_lines,
                "hin_lines":       hin_lines,
                "src_cent_native": src_cent_native,
                "src_cent_hindi":  src_cent_hindi,
                "hin_cent_native": hin_cent_native,
                "hin_cent_common": hin_cent_common,
            }

    return data


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────────────

def run_within_pair(corpus_data: dict, pairs: List[str], datasets: List[str]) -> list:
    """Within-pair: same language pair, different datasets."""
    results = []
    print("\n" + "="*70)
    print("WITHIN-PAIR COMPARISONS  (same language pair, different datasets)")
    print("="*70)

    for pair in pairs:
        print(f"\n  Language pair: {pair}")
        for ds_a, ds_b in combinations(datasets, 2):
            rec_a = corpus_data[pair].get(ds_a)
            rec_b = corpus_data[pair].get(ds_b)
            if rec_a is None or rec_b is None:
                continue

            for side in ("Hindi", "Source"):
                if side == "Hindi":
                    lines_a = rec_a["hin_lines"]
                    lines_b = rec_b["hin_lines"]
                    # same language pair → native Hindi embeddings are comparable
                    cent_a  = rec_a["hin_cent_native"]
                    cent_b  = rec_b["hin_cent_native"]
                else:
                    lines_a = rec_a["src_lines"]
                    lines_b = rec_b["src_lines"]
                    cent_a  = rec_a["src_cent_native"]
                    cent_b  = rec_b["src_cent_native"]

                m = compute_all_metrics(lines_a, lines_b, cent_a, cent_b)
                tag = f"{ds_a}↔{ds_b}"
                print(f"    {side:<7} {tag:<12}  "
                      f"CosSim={m['CosSim']:>6.4f}  "
                      f"TokJacc={m['TokJacc']:>6.4f}  "
                      f"ChrJacc={m['ChrJacc']:>6.4f}  "
                      f"ChrJSD={m['ChrJSD']:>6.4f}")
                results.append({
                    "Comparison": "within-pair",
                    "Pair_A": pair, "Pair_B": pair,
                    "Dataset_A": ds_a, "Dataset_B": ds_b,
                    "Side": side,
                    "N_A": len(lines_a), "N_B": len(lines_b),
                    **m,
                })
    return results


def run_across_pair(corpus_data: dict, pairs: List[str], datasets: List[str]) -> list:
    """Across-pair: same dataset, different language pairs."""
    results = []
    print("\n" + "="*70)
    print("ACROSS-PAIR COMPARISONS  (same dataset, different language pairs)")
    print("="*70)

    for ds in datasets:
        print(f"\n  Dataset: {ds}")
        for pair_a, pair_b in combinations(pairs, 2):
            rec_a = corpus_data[pair_a].get(ds)
            rec_b = corpus_data[pair_b].get(ds)
            if rec_a is None or rec_b is None:
                continue

            for side in ("Hindi", "Source"):
                if side == "Hindi":
                    lines_a = rec_a["hin_lines"]
                    lines_b = rec_b["hin_lines"]
                    # common Hindi model gives a shared embedding space
                    cent_a  = rec_a["hin_cent_common"]
                    cent_b  = rec_b["hin_cent_common"]
                else:
                    lines_a = rec_a["src_lines"]
                    lines_b = rec_b["src_lines"]
                    # both mapped to Hindi space via Procrustes → comparable
                    cent_a  = rec_a["src_cent_hindi"]
                    cent_b  = rec_b["src_cent_hindi"]

                m = compute_all_metrics(lines_a, lines_b, cent_a, cent_b)
                tag = f"{pair_a}↔{pair_b}"
                print(f"    {side:<7} {tag:<22}  "
                      f"CosSim={m['CosSim']:>6.4f}  "
                      f"TokJacc={m['TokJacc']:>6.4f}  "
                      f"ChrJacc={m['ChrJacc']:>6.4f}  "
                      f"ChrJSD={m['ChrJSD']:>6.4f}")
                results.append({
                    "Comparison": "across-pair",
                    "Pair_A": pair_a, "Pair_B": pair_b,
                    "Dataset_A": ds, "Dataset_B": ds,
                    "Side": side,
                    "N_A": len(lines_a), "N_B": len(lines_b),
                    **m,
                })
    return results


def print_summary(within: list, across: list):
    """Print mean scores for each metric, comparing within-pair vs across-pair."""
    print("\n\n" + "="*70)
    print("SUMMARY: within-pair vs across-pair mean similarity")
    print("="*70)
    metrics = ["CosSim", "TokJacc", "ChrJacc", "ChrJSD"]

    for side in ("Hindi", "Source"):
        print(f"\n  Side: {side}")
        print(f"  {'Scope':<14} " + "  ".join(f"{m:>10}" for m in metrics))
        print("  " + "-" * 60)
        for label, rows in [("within-pair", within), ("across-pair", across)]:
            sub = [r for r in rows if r["Side"] == side]
            if not sub:
                continue
            means = {m: sum(r[m] for r in sub) / len(sub) for m in metrics}
            vals  = "  ".join(f"{means[m]:>10.4f}" for m in metrics)
            print(f"  {label:<14} {vals}   (n={len(sub)})")


def save_csv(results: list, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["Comparison", "Pair_A", "Pair_B", "Dataset_A", "Dataset_B",
              "Side", "N_A", "N_B", "CosSim", "TokJacc", "ChrJacc", "ChrJSD"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nCSV saved: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="output/corpus-similarity/results.csv")
    ap.add_argument("--pairs", nargs="+", choices=PAIRS, default=PAIRS)
    ap.add_argument("--datasets", nargs="+", choices=DATASET_NAMES, default=DATASET_NAMES)
    args = ap.parse_args()

    print("Pre-computing corpus centroids ...")
    corpus_data = precompute(args.pairs, args.datasets)

    within  = run_within_pair(corpus_data, args.pairs, args.datasets)
    across  = run_across_pair(corpus_data, args.pairs, args.datasets)

    print_summary(within, across)
    save_csv(within + across, Path(args.csv))


if __name__ == "__main__":
    main()
