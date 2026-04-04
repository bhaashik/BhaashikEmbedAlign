#!/usr/bin/env python3
"""Thorough bilingual quality evaluation comparing three parallel corpus datasets.

PRIMARY QUESTION
  Is the repaired BMM corpus actually clean? Compare its per-sentence-pair
  similarity distribution against HT (LLM-translated, always aligned) and
  NLLB (large crawled data, used to train the Procrustes mapping).

WHAT WE MEASURE
  1. WITHIN-PAIR SENTENCE SIMILARITY  ← primary quality signal
     For every (src, tgt) pair: map src centroid to Hindi space via Procrustes,
     then compute cosine with the tgt centroid.  A high score means the two
     sentences are translations of each other; a low score means they are not.
     If BMM is truly cleaned up its distribution should look like HT.
     Note: NLLB is the training data for the Procrustes mapping, so its scores
     are in-distribution and expected to be somewhat higher — treat it as an
     upper-bound reference, not a gold standard.

  2. SENTENCE LENGTH STATISTICS
     Token-count lengths, src/tgt length ratios, and Pearson length correlation.
     A well-aligned corpus has mean ratio ≈ 1.0, low spread, and high correlation.

  3. CROSS-DATASET CORPUS SIMILARITY
     Between every pair of datasets: corpus-centroid cosine (in shared Hindi
     space), token-type Jaccard, and character-trigram Jaccard.
     Tells us how much domain / vocabulary overlap the three datasets share.

  4. SIMILARITY DISTRIBUTION HISTOGRAMS
     Buckets the per-pair scores into 10 bins to visualise the score shape.

Datasets
  BMM  — human-created, was heavily mixed up; DP-repaired
         (output/repair-eval-data/final-combined-renamed/)
  HT   — LLM-translated Hindi Treebank, always properly sentence-aligned
         (input/Hindi-Treebank/)
  NLLB — OPUS NLLB v1 parallel data; also the Procrustes training source
         (input/nllb-parallel/)

Language pairs: bho-hin, mag-hin, mai-hin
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

import fasttext  # native fasttext library 0.9.3

# ──────────────────────────────────────────────────────────────────────────────
# Data loaders (same as evaluate_corpus_similarity.py)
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
    cfg = {
        "bho-hin": ("bho-hi/NLLB.bho-hi.bho", "bho-hi/NLLB.bho-hi.hi"),
        "mag-hin": ("hi-mag/NLLB.hi-mag.mag", "hi-mag/NLLB.hi-mag.hi"),
        "mai-hin": ("hi-mai/NLLB.hi-mai.mai", "hi-mai/NLLB.hi-mai.hi"),
    }
    sp, hp = cfg[pair]
    src_lines, hin_lines = read_plain(base / sp), read_plain(base / hp)
    assert len(src_lines) == len(hin_lines)
    return src_lines, hin_lines


def load_ht(pair: str) -> Tuple[List[str], List[str]]:
    base = PROJECT_ROOT / "input/Hindi-Treebank"
    src_lang = pair.split("-")[0]
    hin_root, src_root = base / "hin", base / src_lang / "final_clean"
    file_pairs: List[Tuple[Path, Path]] = []
    for hin_file in sorted(hin_root.rglob("*.conllu")):
        rel = hin_file.relative_to(hin_root).with_suffix("")
        src_file = src_root / rel.parent / (rel.name + ".txt")
        if src_file.exists():
            file_pairs.append((hin_file, src_file))
    hin_lines, src_lines = [], []
    for hin_file, src_file in file_pairs:
        hin_sents  = extract_sentences_conllu(hin_file)
        src_sents  = read_plain(src_file)
        n = min(len(hin_sents), len(src_sents))
        hin_lines.extend(hin_sents[:n])
        src_lines.extend(src_sents[:n])
    return src_lines, hin_lines


LOADERS      = {"BMM": load_bmm, "NLLB": load_nllb, "HT": load_ht}
DATASET_NAMES = ["BMM", "NLLB", "HT"]
PAIRS         = ["bho-hin", "mag-hin", "mai-hin"]

PAIR_META = {
    "bho-hin": {
        "src_model": PROJECT_ROOT / "models/bilingual/bho-hin/fasttext.bho.bin",
        "hin_model": PROJECT_ROOT / "models/bilingual/bho-hin/fasttext.hi.bin",
        "mapping":   PROJECT_ROOT / "models/bilingual/bho-hin/procrustes.bho-hi.npz",
    },
    "mag-hin": {
        "src_model": PROJECT_ROOT / "models/bilingual/mag-hin/fasttext.mag.bin",
        "hin_model": PROJECT_ROOT / "models/bilingual/mag-hin/fasttext.hi.bin",
        "mapping":   PROJECT_ROOT / "models/bilingual/mag-hin/procrustes.mag-hi.npz",
    },
    "mai-hin": {
        "src_model": PROJECT_ROOT / "models/bilingual/mai-hin/fasttext.mai.bin",
        "hin_model": PROJECT_ROOT / "models/bilingual/mai-hin/fasttext.hi.bin",
        "mapping":   PROJECT_ROOT / "models/bilingual/mai-hin/procrustes.mai-hi.npz",
    },
}

_FT_CACHE:  Dict[str, object] = {}
_MAP_CACHE: Dict[str, dict]   = {}


def load_ft(path: Path):
    key = str(path)
    if key not in _FT_CACHE:
        print(f"    Loading FastText: {path.name} ...", flush=True)
        _FT_CACHE[key] = fasttext.load_model(str(path))
    return _FT_CACHE[key]


def load_mapping(path: Path) -> dict:
    key = str(path)
    if key not in _MAP_CACHE:
        data = np.load(str(path))
        _MAP_CACHE[key] = {
            "W":    data["mapping_matrix"],
            "s_mu": data["source_mean"],
            "t_mu": data["target_mean"],
        }
    return _MAP_CACHE[key]


# ──────────────────────────────────────────────────────────────────────────────
# Vectorisation (batched)
# ──────────────────────────────────────────────────────────────────────────────

def encode_batch(model, sentences: List[str]) -> np.ndarray:
    """(N, d) matrix of sentence vectors via fasttext.get_sentence_vector."""
    return np.array([model.get_sentence_vector(s) for s in sentences])


def apply_procrustes(vecs: np.ndarray, mapping: dict) -> np.ndarray:
    """Map an (N, d) source matrix to Hindi space: center → rotate → recenter."""
    centered = vecs - mapping["s_mu"]
    rotated  = centered @ mapping["W"]
    return rotated + mapping["t_mu"]


def cosine_pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise cosine similarity between rows of a and b. Returns (N,)."""
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    a_norm = np.where(a_norm == 0, 1.0, a_norm)
    b_norm = np.where(b_norm == 0, 1.0, b_norm)
    return (a / a_norm * (b / b_norm)).sum(axis=1)


def cosine_between(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two single vectors."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Distribution helpers
# ──────────────────────────────────────────────────────────────────────────────

def sim_stats(scores: np.ndarray) -> dict:
    return {
        "N":       len(scores),
        "mean":    round(float(scores.mean()), 4),
        "median":  round(float(np.median(scores)), 4),
        "std":     round(float(scores.std()), 4),
        "Q05":     round(float(np.percentile(scores,  5)), 4),
        "Q25":     round(float(np.percentile(scores, 25)), 4),
        "Q75":     round(float(np.percentile(scores, 75)), 4),
        "Q95":     round(float(np.percentile(scores, 95)), 4),
        "pct_neg": round(float((scores < 0.0).mean() * 100), 1),
        "pct_30":  round(float((scores >= 0.30).mean() * 100), 1),
        "pct_50":  round(float((scores >= 0.50).mean() * 100), 1),
        "pct_70":  round(float((scores >= 0.70).mean() * 100), 1),
    }


def histogram(scores: np.ndarray, bins: int = 10, width: int = 40) -> str:
    """ASCII histogram of score distribution in [-1, 1]."""
    edges = np.linspace(-1.0, 1.0, bins + 1)
    counts, _ = np.histogram(scores, bins=edges)
    total      = len(scores)
    lines      = []
    for i, c in enumerate(counts):
        lo, hi  = edges[i], edges[i + 1]
        bar_len = int(c / total * width)
        bar     = "█" * bar_len
        lines.append(f"    [{lo:+.1f},{hi:+.1f})  {bar:<{width}}  {c:6d} ({c/total*100:4.1f}%)")
    return "\n".join(lines)


def length_stats(src_lines: List[str], hin_lines: List[str]) -> dict:
    src_lens = np.array([len(s.split()) for s in src_lines], dtype=float)
    hin_lens = np.array([len(s.split()) for s in hin_lines], dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratios = np.where(hin_lens > 0, src_lens / hin_lens, np.nan)
    valid = ratios[~np.isnan(ratios)]
    in_range = float(((valid >= 0.5) & (valid <= 2.0)).mean() * 100)
    # Pearson correlation
    mask = (src_lens > 0) & (hin_lens > 0)
    corr = float(np.corrcoef(src_lens[mask], hin_lens[mask])[0, 1]) if mask.sum() > 1 else 0.0
    return {
        "src_mean_len": round(float(src_lens.mean()), 1),
        "hin_mean_len": round(float(hin_lens.mean()), 1),
        "ratio_mean":   round(float(valid.mean()), 3),
        "ratio_std":    round(float(valid.std()),  3),
        "pct_in_range": round(in_range, 1),
        "len_pearson":  round(corr, 4),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Text-level corpus similarity (for cross-dataset comparison)
# ──────────────────────────────────────────────────────────────────────────────

def token_jaccard(a: List[str], b: List[str]) -> float:
    va = set(t for s in a for t in s.split())
    vb = set(t for s in b for t in s.split())
    return len(va & vb) / len(va | vb) if va | vb else 1.0


def char_ngram_jaccard(a: List[str], b: List[str], n: int = 3) -> float:
    def ngrams(lines):
        s = set()
        for l in lines:
            for i in range(len(l) - n + 1):
                s.add(l[i:i+n])
        return s
    sa, sb = ngrams(a), ngrams(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def char_ngram_jsd_sim(a: List[str], b: List[str], n: int = 3) -> float:
    def freqs(lines):
        cnt: Counter = Counter()
        for l in lines:
            for i in range(len(l) - n + 1):
                cnt[l[i:i+n]] += 1
        total = sum(cnt.values())
        return {k: v / total for k, v in cnt.items()} if total else {}
    p, q = freqs(a), freqs(b)
    vocab = set(p) | set(q)
    if not vocab:
        return 1.0
    pv = np.array([p.get(k, 0.0) for k in vocab])
    qv = np.array([q.get(k, 0.0) for k in vocab])
    mv = 0.5 * (pv + qv)
    def kl(x, m):
        mask = x > 0
        return float(np.sum(x[mask] * np.log(x[mask] / m[mask])))
    jsd = 0.5 * kl(pv, mv) + 0.5 * kl(qv, mv)
    return round(float(1.0 - (jsd / np.log(2)) ** 0.5), 4)


# ──────────────────────────────────────────────────────────────────────────────
# Main evaluation
# ──────────────────────────────────────────────────────────────────────────────

def run(pairs: List[str], datasets: List[str]) -> Tuple[list, list, list]:
    sim_rows: list   = []  # per-dataset quality stats
    len_rows: list   = []  # per-dataset length stats
    xdset_rows: list = []  # cross-dataset corpus similarity

    for pair in pairs:
        meta    = PAIR_META[pair]
        src_ft  = load_ft(meta["src_model"])
        hin_ft  = load_ft(meta["hin_model"])
        mapping = load_mapping(meta["mapping"])

        # Cache of (src_lines, hin_lines, src_mapped_centroid, hin_centroid)
        # for cross-dataset comparison at the end of each pair.
        cache: Dict[str, dict] = {}

        print(f"\n{'='*72}")
        print(f"LANGUAGE PAIR: {pair}")
        print(f"{'='*72}")

        for ds in datasets:
            print(f"\n  [{ds}]", flush=True)
            try:
                src_lines, hin_lines = LOADERS[ds](pair)
            except Exception as e:
                print(f"    ERROR loading: {e}")
                continue

            n = len(src_lines)
            print(f"    {n:,} pairs — encoding ...", flush=True)

            # ── encode (batched) ──────────────────────────────────────
            src_vecs = encode_batch(src_ft, src_lines)      # (N, d)
            hin_vecs = encode_batch(hin_ft, hin_lines)      # (N, d)

            # Map source → Hindi space
            src_mapped = apply_procrustes(src_vecs, mapping) # (N, d)

            # Per-pair cosine similarity
            sims = cosine_pairwise(src_mapped, hin_vecs)     # (N,)

            # Corpus centroids (for cross-dataset comparison)
            src_centroid = src_mapped.mean(axis=0)
            hin_centroid = hin_vecs.mean(axis=0)
            cache[ds] = {
                "src_lines":    src_lines,
                "hin_lines":    hin_lines,
                "src_centroid": src_centroid,
                "hin_centroid": hin_centroid,
            }

            # ── 1. Similarity stats ───────────────────────────────────
            st = sim_stats(sims)
            print(f"    Bilingual similarity:  mean={st['mean']:.4f}  "
                  f"median={st['median']:.4f}  std={st['std']:.4f}")
            print(f"    Percentiles: Q05={st['Q05']:.3f}  Q25={st['Q25']:.3f}  "
                  f"Q75={st['Q75']:.3f}  Q95={st['Q95']:.3f}")
            print(f"    % below 0:   {st['pct_neg']:5.1f}%   "
                  f"≥0.30: {st['pct_30']:5.1f}%   "
                  f"≥0.50: {st['pct_50']:5.1f}%   "
                  f"≥0.70: {st['pct_70']:5.1f}%")
            print(histogram(sims))
            sim_rows.append({"Pair": pair, "Dataset": ds, **st})

            # ── 2. Length stats ───────────────────────────────────────
            ls = length_stats(src_lines, hin_lines)
            print(f"    Lengths: src_avg={ls['src_mean_len']:.1f}  "
                  f"hin_avg={ls['hin_mean_len']:.1f}  "
                  f"ratio={ls['ratio_mean']:.3f}±{ls['ratio_std']:.3f}  "
                  f"in[0.5,2.0]={ls['pct_in_range']:.1f}%  "
                  f"pearson_r={ls['len_pearson']:.4f}")
            len_rows.append({"Pair": pair, "Dataset": ds, **ls})

        # ── 3. Cross-dataset corpus similarity ────────────────────────
        print(f"\n  Cross-dataset corpus similarity ({pair})")
        print(f"  {'Comparison':<14} {'Side':<7} {'CosSim':>8}  "
              f"{'TokJacc':>8}  {'ChrJacc':>8}  {'ChrJSD':>8}")
        print("  " + "-"*62)
        for ds_a, ds_b in combinations(datasets, 2):
            if ds_a not in cache or ds_b not in cache:
                continue
            rec_a, rec_b = cache[ds_a], cache[ds_b]
            tag = f"{ds_a}↔{ds_b}"
            for side, cl_a, cl_b, la, lb in [
                ("Src(→Hi)",
                 rec_a["src_centroid"], rec_b["src_centroid"],
                 rec_a["src_lines"],    rec_b["src_lines"]),
                ("Hindi",
                 rec_a["hin_centroid"], rec_b["hin_centroid"],
                 rec_a["hin_lines"],    rec_b["hin_lines"]),
            ]:
                cos  = round(cosine_between(cl_a, cl_b), 4)
                tj   = round(token_jaccard(la, lb), 4)
                cj   = round(char_ngram_jaccard(la, lb), 4)
                cjsd = char_ngram_jsd_sim(la, lb)
                print(f"  {tag:<14} {side:<7} {cos:>8.4f}  "
                      f"{tj:>8.4f}  {cj:>8.4f}  {cjsd:>8.4f}")
                xdset_rows.append({
                    "Pair": pair, "Dataset_A": ds_a, "Dataset_B": ds_b,
                    "Side": side,
                    "N_A": len(la), "N_B": len(lb),
                    "CosSim": cos, "TokJacc": tj, "ChrJacc": cj, "ChrJSD": cjsd,
                })

    return sim_rows, len_rows, xdset_rows


# ──────────────────────────────────────────────────────────────────────────────
# Summary tables
# ──────────────────────────────────────────────────────────────────────────────

def print_summary(sim_rows: list, len_rows: list, xdset_rows: list,
                  pairs: List[str], datasets: List[str] = DATASET_NAMES):
    print("\n\n" + "="*72)
    print("SUMMARY TABLE 1 — Per-pair bilingual similarity by dataset")
    print("  (primary quality signal: are sentence pairs actual translations?)")
    print("="*72)
    hdr = (f"  {'Pair':<10} {'Dataset':<7} {'N':>8}  "
           f"{'mean':>7}  {'median':>7}  {'std':>6}  "
           f"{'Q25':>6}  {'Q75':>6}  "
           f"{'≥0.3%':>6}  {'≥0.5%':>6}  {'≥0.7%':>6}  {'<0%':>5}")
    print(hdr)
    print("  " + "-"*95)
    for r in sim_rows:
        flag = "  ← in-distribution" if r["Dataset"] == "NLLB" else ""
        print(f"  {r['Pair']:<10} {r['Dataset']:<7} {r['N']:>8,}  "
              f"{r['mean']:>7.4f}  {r['median']:>7.4f}  {r['std']:>6.4f}  "
              f"{r['Q25']:>6.3f}  {r['Q75']:>6.3f}  "
              f"{r['pct_30']:>6.1f}  {r['pct_50']:>6.1f}  {r['pct_70']:>6.1f}  "
              f"{r['pct_neg']:>5.1f}{flag}")

    print("\n\n" + "="*72)
    print("SUMMARY TABLE 2 — Sentence length quality by dataset")
    print("  (ratio = src_tokens / hin_tokens; good corpus: ratio≈1, high r)")
    print("="*72)
    hdr2 = (f"  {'Pair':<10} {'Dataset':<7}  "
            f"{'src_avg':>7}  {'hin_avg':>7}  "
            f"{'ratio':>7}  {'±std':>6}  {'in[.5,2]%':>9}  {'pearson_r':>9}")
    print(hdr2)
    print("  " + "-"*72)
    for r in len_rows:
        print(f"  {r['Pair']:<10} {r['Dataset']:<7}  "
              f"{r['src_mean_len']:>7.1f}  {r['hin_mean_len']:>7.1f}  "
              f"{r['ratio_mean']:>7.3f}  {r['ratio_std']:>6.3f}  "
              f"{r['pct_in_range']:>9.1f}  {r['len_pearson']:>9.4f}")

    print("\n\n" + "="*72)
    print("SUMMARY TABLE 3 — Cross-dataset corpus similarity")
    print("  (how similar are the three datasets in vocabulary and content?)")
    print("="*72)
    hdr3 = (f"  {'Pair':<10} {'Comparison':<12} {'Side':<10}  "
            f"{'CosSim':>8}  {'TokJacc':>8}  {'ChrJacc':>8}  {'ChrJSD':>8}")
    print(hdr3)
    print("  " + "-"*70)
    cur_pair = None
    for r in xdset_rows:
        if r["Pair"] != cur_pair:
            if cur_pair is not None:
                print()
            cur_pair = r["Pair"]
        tag = f"{r['Dataset_A']}↔{r['Dataset_B']}"
        print(f"  {r['Pair']:<10} {tag:<12} {r['Side']:<10}  "
              f"{r['CosSim']:>8.4f}  {r['TokJacc']:>8.4f}  "
              f"{r['ChrJacc']:>8.4f}  {r['ChrJSD']:>8.4f}")

    # Dataset-level averages across all language pairs (sim only)
    print("\n\n" + "="*72)
    print("SUMMARY TABLE 4 — Dataset means averaged across all language pairs")
    print("  (direct dataset-vs-dataset comparison)")
    print("="*72)
    for ds in datasets:
        rows = [r for r in sim_rows if r["Dataset"] == ds]
        if not rows:
            continue
        avg_mean   = sum(r["mean"]   for r in rows) / len(rows)
        avg_median = sum(r["median"] for r in rows) / len(rows)
        avg_pct50  = sum(r["pct_50"] for r in rows) / len(rows)
        avg_pct70  = sum(r["pct_70"] for r in rows) / len(rows)
        avg_neg    = sum(r["pct_neg"] for r in rows) / len(rows)
        note = " (Procrustes training data — scores biased up)" if ds == "NLLB" else ""
        print(f"  {ds:<6}  mean={avg_mean:.4f}  median={avg_median:.4f}  "
              f"≥0.5%={avg_pct50:.1f}  ≥0.7%={avg_pct70:.1f}  <0%={avg_neg:.1f}{note}")

    len_ds_rows = {}
    for r in len_rows:
        len_ds_rows.setdefault(r["Dataset"], []).append(r)
    print()
    for ds, rows in len_ds_rows.items():
        avg_r = sum(r["ratio_mean"] for r in rows) / len(rows)
        avg_corr = sum(r["len_pearson"] for r in rows) / len(rows)
        avg_range = sum(r["pct_in_range"] for r in rows) / len(rows)
        print(f"  {ds:<6}  avg_ratio={avg_r:.3f}  avg_pearson_r={avg_corr:.4f}  "
              f"avg_in[0.5,2]%={avg_range:.1f}")


def save_csvs(sim_rows: list, len_rows: list, xdset_rows: list, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    sim_fields  = ["Pair", "Dataset", "N", "mean", "median", "std",
                   "Q05", "Q25", "Q75", "Q95", "pct_neg", "pct_30", "pct_50", "pct_70"]
    len_fields  = ["Pair", "Dataset", "src_mean_len", "hin_mean_len",
                   "ratio_mean", "ratio_std", "pct_in_range", "len_pearson"]
    xdst_fields = ["Pair", "Dataset_A", "Dataset_B", "Side",
                   "N_A", "N_B", "CosSim", "TokJacc", "ChrJacc", "ChrJSD"]

    def write(rows, fields, name):
        p = out_dir / name
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        print(f"Saved: {p}")

    write(sim_rows,   sim_fields,  "pair_similarity.csv")
    write(len_rows,   len_fields,  "length_stats.csv")
    write(xdset_rows, xdst_fields, "cross_dataset.csv")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="output/dataset-quality",
                    help="Directory to save CSV results (default: %(default)s)")
    ap.add_argument("--pairs",    nargs="+", choices=PAIRS,         default=PAIRS)
    ap.add_argument("--datasets", nargs="+", choices=DATASET_NAMES, default=DATASET_NAMES)
    args = ap.parse_args()

    sim_rows, len_rows, xdset_rows = run(args.pairs, args.datasets)
    print_summary(sim_rows, len_rows, xdset_rows, args.pairs, args.datasets)
    save_csvs(sim_rows, len_rows, xdset_rows, Path(args.out_dir))


if __name__ == "__main__":
    main()
