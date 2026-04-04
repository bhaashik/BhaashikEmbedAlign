#!/usr/bin/env python3
"""Identify alignment break and recovery points in a parallel corpus.

Combines cross-lingual bilingual similarity (FastText + Procrustes) with
sentence-length distribution models to detect where alignment quality drops
(BREAK) and recovers (RECOVERY).  Designed primarily for mai-hin BMM, where
the Procrustes mapping is globally biased and raw cosine alone is unreliable.

ALGORITHM
─────────
For each sentence pair i in the target corpus:

  Signal 1 — cross-lingual cosine
    c_i = cos(procrustes(embed(src_i)), embed(hin_i))

  Signal 2 — log length-ratio
    lr_i = log(len_src_i / max(len_hin_i, 1))

  Signal 3 — Normal length log-probability  [Gale-Church 1993]
    N_i = log N(lr_i ; μ_lr, σ_lr)

  Signal 4 — Poisson length log-probability  [Brown et al. 1991]
    P_i = log Poisson(len_hin_i ; λ · len_src_i)

Reference parameters (μ_c, σ_c, μ_lr, σ_lr, λ, μ_N, σ_N, μ_P, σ_P) are
estimated from the HT dataset for the same language pair — it is LLM-translated
and always properly sentence-aligned, providing a clean external reference.

All signals are z-scored against the HT reference before combining:

  z_cos = (c_i − μ_c) / σ_c
  z_N   = (N_i − μ_N) / σ_N
  z_P   = (P_i − μ_P) / σ_P

  Q_normal(i)  = α · z_cos(i) + (1−α) · z_N(i)
  Q_poisson(i) = α · z_cos(i) + (1−α) · z_P(i)

Both Q scores are smoothed with a symmetric rolling window (default W=7), then
segmented by two methods that are run independently for each score:

  Threshold   BAD if Q̄(i) < μ_corpus − k · σ_corpus
  CUSUM       lower-side CUSUM; alarm when sustained drop > H

Per-pair label: GOOD / SUSPECT (one method flags) / BAD (both agree)
Consensus label across Normal and Poisson: maximum severity.

Outputs (under output/alignment-analysis/):
  {pair}-{dataset}-scores.tsv      — per-pair all signals and labels
  {pair}-{dataset}-segments.tsv    — contiguous labelled segments
  {pair}-{dataset}-breakpoints.tsv — BREAK/RECOVERY events with context
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import fasttext  # native fasttext library

# ──────────────────────────────────────────────────────────────────────────────
# Data loaders (same as evaluate_dataset_quality.py)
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
        src, hin = [], []
        for sp, hp in parts:
            src.extend(read_plain(sp)); hin.extend(read_plain(hp))
    elif pair == "mag-hin":
        src = read_plain(base / "mag-hin/mag-hin.mag")
        hin = read_plain(base / "mag-hin/mag-hin.hin")
    elif pair == "mai-hin":
        src = read_plain(base / "mai-hin/mai-hin.mai")
        hin = read_plain(base / "mai-hin/mai-hin.hin")
    else:
        raise ValueError(pair)
    assert len(src) == len(hin), f"line mismatch: {len(src)} vs {len(hin)}"
    return src, hin


def load_nllb(pair: str) -> Tuple[List[str], List[str]]:
    base = PROJECT_ROOT / "input/nllb-parallel"
    cfg = {
        "bho-hin": ("bho-hi/NLLB.bho-hi.bho", "bho-hi/NLLB.bho-hi.hi"),
        "mag-hin": ("hi-mag/NLLB.hi-mag.mag", "hi-mag/NLLB.hi-mag.hi"),
        "mai-hin": ("hi-mai/NLLB.hi-mai.mai", "hi-mai/NLLB.hi-mai.hi"),
    }
    sp, hp = cfg[pair]
    src, hin = read_plain(base / sp), read_plain(base / hp)
    assert len(src) == len(hin)
    return src, hin


def load_ht(pair: str) -> Tuple[List[str], List[str]]:
    base = PROJECT_ROOT / "input/Hindi-Treebank"
    lang = pair.split("-")[0]
    hin_root = base / "hin"
    src_root = base / lang / "final_clean"
    file_pairs = []
    for hf in sorted(hin_root.rglob("*.conllu")):
        rel = hf.relative_to(hin_root).with_suffix("")
        sf = src_root / rel.parent / (rel.name + ".txt")
        if sf.exists():
            file_pairs.append((hf, sf))
    hin_lines, src_lines = [], []
    for hf, sf in file_pairs:
        hs = extract_sentences_conllu(hf)
        ss = read_plain(sf)
        n = min(len(hs), len(ss))
        hin_lines.extend(hs[:n]); src_lines.extend(ss[:n])
    return src_lines, hin_lines


LOADERS = {"BMM": load_bmm, "NLLB": load_nllb, "HT": load_ht}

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
        print(f"  Loading FastText: {path.name} ...", flush=True)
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
# Embedding and Procrustes (reused from evaluate_dataset_quality.py)
# ──────────────────────────────────────────────────────────────────────────────

def encode_batch(model, sentences: List[str]) -> np.ndarray:
    return np.array([model.get_sentence_vector(s) for s in sentences])


def apply_procrustes(vecs: np.ndarray, mapping: dict) -> np.ndarray:
    return (vecs - mapping["s_mu"]) @ mapping["W"] + mapping["t_mu"]


def cosine_pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_n = np.linalg.norm(a, axis=1, keepdims=True)
    b_n = np.linalg.norm(b, axis=1, keepdims=True)
    a_n[a_n == 0] = 1.0
    b_n[b_n == 0] = 1.0
    return (a / a_n * (b / b_n)).sum(axis=1)


def compute_cosines(src_lines: List[str], hin_lines: List[str],
                    ft_src, ft_hin, mapping: dict) -> np.ndarray:
    src_vecs = encode_batch(ft_src, src_lines)
    hin_vecs = encode_batch(ft_hin, hin_lines)
    src_mapped = apply_procrustes(src_vecs, mapping)
    return cosine_pairwise(src_mapped, hin_vecs)


# ──────────────────────────────────────────────────────────────────────────────
# Length distribution models
# ──────────────────────────────────────────────────────────────────────────────

def log_factorial(k: int) -> float:
    """log(k!) using exact sum for k≤20, Stirling approximation for k>20."""
    if k <= 1:
        return 0.0
    if k <= 20:
        return float(sum(math.log(i) for i in range(2, k + 1)))
    return k * math.log(k) - k + 0.5 * math.log(2.0 * math.pi * k)


def log_poisson(k: int, lam: float) -> float:
    """log P(k; Poisson(lam))."""
    if lam <= 0 or k < 0:
        return -50.0
    if k == 0:
        return -lam
    return k * math.log(lam) - lam - log_factorial(k)


def log_normal_pdf(x: float, mu: float, sigma: float) -> float:
    """log N(x; mu, sigma)."""
    if sigma <= 0:
        return -50.0
    return -0.5 * ((x - mu) / sigma) ** 2 - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)


def token_lengths(lines: List[str]) -> np.ndarray:
    return np.array([len(s.split()) for s in lines], dtype=float)


def log_ratios(src_lens: np.ndarray, hin_lens: np.ndarray) -> np.ndarray:
    """log(src_len / max(hin_len, 1)) per pair."""
    hin_safe = np.where(hin_lens > 0, hin_lens, 1.0)
    src_safe = np.where(src_lens > 0, src_lens, 1.0)
    return np.log(src_safe / hin_safe)


def compute_length_scores_normal(src_lens: np.ndarray, hin_lens: np.ndarray,
                                  mu_lr: float, sigma_lr: float) -> np.ndarray:
    lr = log_ratios(src_lens, hin_lens)
    return np.array([log_normal_pdf(r, mu_lr, sigma_lr) for r in lr])


def compute_length_scores_poisson(src_lens: np.ndarray, hin_lens: np.ndarray,
                                   lambda_: float) -> np.ndarray:
    N = len(src_lens)
    scores = np.empty(N)
    for i in range(N):
        s = max(int(src_lens[i]), 1)
        h = int(hin_lens[i])
        scores[i] = log_poisson(h, lambda_ * s)
    return scores


# ──────────────────────────────────────────────────────────────────────────────
# Reference parameter estimation
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class RefParams:
    # Cosine
    mu_c:     float = 0.0
    sigma_c:  float = 1.0
    # Log-ratio (Normal model)
    mu_lr:    float = 0.0
    sigma_lr: float = 1.0
    # Poisson lambda
    lambda_:  float = 1.0
    # Normal log-prob distribution (for z-scoring)
    mu_N:     float = 0.0
    sigma_N:  float = 1.0
    # Poisson log-prob distribution (for z-scoring)
    mu_P:     float = 0.0
    sigma_P:  float = 1.0


def estimate_reference_params(src_ref: List[str], hin_ref: List[str],
                               ft_src, ft_hin, mapping: dict,
                               source: str = "HT") -> RefParams:
    """Estimate all reference distribution parameters from a known-good corpus."""
    print(f"  Estimating reference params from {source} ({len(src_ref):,} pairs) ...",
          flush=True)
    p = RefParams()

    src_lens = token_lengths(src_ref)
    hin_lens = token_lengths(hin_ref)

    # Log-ratio parameters (Normal model)
    lr = log_ratios(src_lens, hin_lens)
    p.mu_lr    = float(lr.mean())
    p.sigma_lr = float(lr.std()) if lr.std() > 0 else 1.0

    # Poisson lambda
    p.lambda_ = float(hin_lens.mean()) / float(src_lens[src_lens > 0].mean())

    # Length log-prob distributions (for z-scoring later)
    logp_N = compute_length_scores_normal(src_lens, hin_lens, p.mu_lr, p.sigma_lr)
    p.mu_N    = float(logp_N.mean())
    p.sigma_N = float(logp_N.std()) if logp_N.std() > 0 else 1.0

    logp_P = compute_length_scores_poisson(src_lens, hin_lens, p.lambda_)
    p.mu_P    = float(logp_P.mean())
    p.sigma_P = float(logp_P.std()) if logp_P.std() > 0 else 1.0

    # Cosine distribution
    print(f"    Encoding {source} pairs for cosine reference ...", flush=True)
    cos_ref = compute_cosines(src_ref, hin_ref, ft_src, ft_hin, mapping)
    p.mu_c    = float(cos_ref.mean())
    p.sigma_c = float(cos_ref.std()) if cos_ref.std() > 0 else 1.0

    print(f"    μ_c={p.mu_c:.4f}  σ_c={p.sigma_c:.4f}  "
          f"μ_lr={p.mu_lr:.4f}  σ_lr={p.sigma_lr:.4f}  λ={p.lambda_:.4f}")
    return p


def fallback_params_from_corpus(src_lines: List[str], hin_lines: List[str],
                                 ft_src, ft_hin, mapping: dict) -> RefParams:
    """Robust (median/MAD) parameter estimates from the corpus itself."""
    print("  Falling back to robust self-calibration ...", flush=True)
    p = RefParams()
    src_lens = token_lengths(src_lines)
    hin_lens = token_lengths(hin_lines)
    lr = log_ratios(src_lens, hin_lens)
    p.mu_lr    = float(np.median(lr))
    mad        = float(np.median(np.abs(lr - p.mu_lr)))
    p.sigma_lr = mad * 1.4826 if mad > 0 else 1.0  # MAD → σ scaling for Normal
    p.lambda_  = float(np.median(hin_lens)) / float(np.median(src_lens[src_lens > 0]))

    logp_N = compute_length_scores_normal(src_lens, hin_lens, p.mu_lr, p.sigma_lr)
    p.mu_N    = float(np.median(logp_N))
    mad_N     = float(np.median(np.abs(logp_N - p.mu_N)))
    p.sigma_N = mad_N * 1.4826 if mad_N > 0 else 1.0

    logp_P = compute_length_scores_poisson(src_lens, hin_lens, p.lambda_)
    p.mu_P    = float(np.median(logp_P))
    mad_P     = float(np.median(np.abs(logp_P - p.mu_P)))
    p.sigma_P = mad_P * 1.4826 if mad_P > 0 else 1.0

    cos = compute_cosines(src_lines, hin_lines, ft_src, ft_hin, mapping)
    p.mu_c    = float(np.median(cos))
    mad_c     = float(np.median(np.abs(cos - p.mu_c)))
    p.sigma_c = mad_c * 1.4826 if mad_c > 0 else 1.0

    return p


# ──────────────────────────────────────────────────────────────────────────────
# Scoring
# ──────────────────────────────────────────────────────────────────────────────

def z_score(arr: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return (arr - mu) / max(sigma, 1e-9)


def combine(z_cos: np.ndarray, z_len: np.ndarray, alpha: float) -> np.ndarray:
    return alpha * z_cos + (1.0 - alpha) * z_len


def smooth_rolling(scores: np.ndarray, window: int) -> np.ndarray:
    """Symmetric rolling mean; edge pairs use a smaller window."""
    N = len(scores)
    half = window // 2
    smoothed = np.empty(N)
    for i in range(N):
        lo = max(0, i - half)
        hi = min(N, i + half + 1)
        smoothed[i] = scores[lo:hi].mean()
    return smoothed


# ──────────────────────────────────────────────────────────────────────────────
# Segment detection
# ──────────────────────────────────────────────────────────────────────────────

def detect_threshold(smoothed: np.ndarray, k: float = 1.0,
                     min_run: int = 3) -> np.ndarray:
    """Boolean mask of BAD pairs (threshold method).

    BAD if smoothed[i] < μ - k·σ, where μ and σ are computed from smoothed.
    Short BAD runs (< min_run) are absorbed back to GOOD.
    """
    mu    = smoothed.mean()
    sigma = smoothed.std()
    threshold = mu - k * sigma
    is_bad = smoothed < threshold
    # Absorb short BAD runs
    result = is_bad.copy()
    i = 0
    while i < len(result):
        if result[i]:
            j = i
            while j < len(result) and result[j]:
                j += 1
            if (j - i) < min_run:
                result[i:j] = False
            i = j
        else:
            i += 1
    return result


def detect_cusum(scores: np.ndarray, slack_k: float = 0.25,
                 h_k: float = 5.0) -> np.ndarray:
    """Boolean mask of BAD pairs (lower-side CUSUM method).

    Detects sustained drops in quality.  Parameters:
      slack = slack_k · σ   (allowed deviation before accumulating)
      H     = h_k   · σ    (alarm threshold)
    """
    mu    = float(scores.mean())
    sigma = float(scores.std())
    slack = slack_k * sigma
    H     = h_k * sigma

    N = len(scores)
    is_bad = np.zeros(N, dtype=bool)
    S = 0.0
    t_start = 0

    for i in range(N):
        prev_S = S
        S = max(0.0, S + (mu - scores[i] - slack))
        if prev_S == 0.0 and S > 0.0:
            t_start = i          # start of CUSUM excursion
        if S > H:
            is_bad[t_start:i + 1] = True
            S = 0.0              # reset accumulator after alarm

    return is_bad


def merge_to_label(thresh_bad: np.ndarray, cusum_bad: np.ndarray) -> np.ndarray:
    """Per-pair label: BAD (both agree) / SUSPECT (one only) / GOOD (neither)."""
    labels = np.full(len(thresh_bad), "GOOD", dtype=object)
    labels[thresh_bad ^ cusum_bad] = "SUSPECT"
    labels[thresh_bad & cusum_bad] = "BAD"
    return labels


def consensus(normal_labels: np.ndarray, poisson_labels: np.ndarray) -> np.ndarray:
    """Consensus label: take the maximum severity across Normal and Poisson."""
    score = np.where(normal_labels  == "BAD", 2,
            np.where(normal_labels  == "SUSPECT", 1, 0)) + \
            np.where(poisson_labels == "BAD", 2,
            np.where(poisson_labels == "SUSPECT", 1, 0))
    # If either model gives BAD (score ≥ 2) → BAD
    # If either gives SUSPECT (score ≥ 1) → SUSPECT
    labels = np.full(len(normal_labels), "GOOD", dtype=object)
    labels[score >= 1] = "SUSPECT"
    labels[score >= 2] = "BAD"
    return labels


# ──────────────────────────────────────────────────────────────────────────────
# Segments and breakpoints
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Segment:
    seg_id:          int
    start_idx:       int
    end_idx:         int
    label:           str
    avg_Q_normal:    float = 0.0
    avg_Q_poisson:   float = 0.0
    avg_cos:         float = 0.0
    avg_log_ratio:   float = 0.0

    @property
    def n_pairs(self) -> int:
        return self.end_idx - self.start_idx + 1


def build_segments(labels: np.ndarray, Q_norm: np.ndarray, Q_pois: np.ndarray,
                   cos: np.ndarray, lr: np.ndarray) -> List[Segment]:
    segs: List[Segment] = []
    if len(labels) == 0:
        return segs
    sid = 0
    start = 0
    cur   = labels[0]
    for i in range(1, len(labels)):
        if labels[i] != cur:
            sl = slice(start, i)
            segs.append(Segment(
                seg_id        = sid,
                start_idx     = start,
                end_idx       = i - 1,
                label         = str(cur),
                avg_Q_normal  = float(Q_norm[sl].mean()),
                avg_Q_poisson = float(Q_pois[sl].mean()),
                avg_cos       = float(cos[sl].mean()),
                avg_log_ratio = float(lr[sl].mean()),
            ))
            sid += 1; start = i; cur = labels[i]
    sl = slice(start, len(labels))
    segs.append(Segment(
        seg_id        = sid,
        start_idx     = start,
        end_idx       = len(labels) - 1,
        label         = str(cur),
        avg_Q_normal  = float(Q_norm[sl].mean()),
        avg_Q_poisson = float(Q_pois[sl].mean()),
        avg_cos       = float(cos[sl].mean()),
        avg_log_ratio = float(lr[sl].mean()),
    ))
    return segs


def extract_breakpoints(segments: List[Segment],
                        src_lines: List[str], hin_lines: List[str],
                        context: int = 5) -> List[dict]:
    bps = []
    for k in range(1, len(segments)):
        prev, curr = segments[k - 1], segments[k]
        if prev.label == "GOOD" and curr.label in ("BAD", "SUSPECT"):
            event  = "BREAK"
            at_idx = curr.start_idx
        elif prev.label in ("BAD", "SUSPECT") and curr.label == "GOOD":
            event  = "RECOVERY"
            at_idx = curr.start_idx
        else:
            continue
        lo = max(0, at_idx - context)
        hi = min(len(src_lines) - 1, at_idx + context)
        bps.append({
            "event":         event,
            "at_idx":        at_idx,
            "seg_before":    prev.label,
            "seg_after":     curr.label,
            "context_start": lo,
            "context_end":   hi,
            "src_context":   " | ".join(src_lines[lo:hi + 1]),
            "hin_context":   " | ".join(hin_lines[lo:hi + 1]),
        })
    return bps


# ──────────────────────────────────────────────────────────────────────────────
# Output
# ──────────────────────────────────────────────────────────────────────────────

def write_scores(path: Path, src_lines, hin_lines,
                 src_lens, hin_lens, lr,
                 cos, z_cos,
                 logp_N, logp_P,
                 Q_N, Q_P,
                 Qbar_N, Qbar_P,
                 lbl_N, lbl_P, lbl_consensus):
    fields = ["idx", "src", "hin", "src_len", "hin_len", "log_ratio",
              "cos_sim", "z_cos",
              "logp_normal", "logp_poisson",
              "Q_normal", "Q_poisson",
              "Qbar_normal", "Qbar_poisson",
              "label_normal", "label_poisson", "label"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for i in range(len(src_lines)):
            w.writerow({
                "idx":          i,
                "src":          src_lines[i],
                "hin":          hin_lines[i],
                "src_len":      int(src_lens[i]),
                "hin_len":      int(hin_lens[i]),
                "log_ratio":    round(float(lr[i]), 5),
                "cos_sim":      round(float(cos[i]), 5),
                "z_cos":        round(float(z_cos[i]), 5),
                "logp_normal":  round(float(logp_N[i]), 5),
                "logp_poisson": round(float(logp_P[i]), 5),
                "Q_normal":     round(float(Q_N[i]), 5),
                "Q_poisson":    round(float(Q_P[i]), 5),
                "Qbar_normal":  round(float(Qbar_N[i]), 5),
                "Qbar_poisson": round(float(Qbar_P[i]), 5),
                "label_normal":  lbl_N[i],
                "label_poisson": lbl_P[i],
                "label":         lbl_consensus[i],
            })


def write_segments(path: Path, segments: List[Segment]):
    fields = ["seg_id", "start_idx", "end_idx", "n_pairs", "label",
              "avg_Q_normal", "avg_Q_poisson", "avg_cos", "avg_log_ratio"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for s in segments:
            w.writerow({
                "seg_id":       s.seg_id,
                "start_idx":    s.start_idx,
                "end_idx":      s.end_idx,
                "n_pairs":      s.n_pairs,
                "label":        s.label,
                "avg_Q_normal":  round(s.avg_Q_normal,  4),
                "avg_Q_poisson": round(s.avg_Q_poisson, 4),
                "avg_cos":       round(s.avg_cos,  4),
                "avg_log_ratio": round(s.avg_log_ratio, 4),
            })


def write_breakpoints(path: Path, bps: List[dict]):
    fields = ["event", "at_idx", "seg_before", "seg_after",
              "context_start", "context_end", "src_context", "hin_context"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(bps)


# ──────────────────────────────────────────────────────────────────────────────
# Main analysis for one (pair, dataset)
# ──────────────────────────────────────────────────────────────────────────────

def analyse(pair: str, dataset: str, alpha: float, window: int,
            threshold_k: float, min_run: int,
            slack_k: float, h_k: float,
            out_dir: Path, use_fallback_ref: bool = False):

    print(f"\n{'='*68}")
    print(f"  {pair}  ×  {dataset}")
    print(f"{'='*68}")

    meta    = PAIR_META[pair]
    ft_src  = load_ft(meta["src_model"])
    ft_hin  = load_ft(meta["hin_model"])
    mapping = load_mapping(meta["mapping"])

    # ── Load target corpus ──────────────────────────────────────────
    src_lines, hin_lines = LOADERS[dataset](pair)
    N = len(src_lines)
    print(f"  {N:,} pairs loaded.", flush=True)

    # ── Reference parameters ────────────────────────────────────────
    if use_fallback_ref:
        ref_params = fallback_params_from_corpus(
            src_lines, hin_lines, ft_src, ft_hin, mapping)
    else:
        try:
            ref_src, ref_hin = load_ht(pair)
            ref_params = estimate_reference_params(
                ref_src, ref_hin, ft_src, ft_hin, mapping, source="HT")
        except Exception as e:
            print(f"  HT reference failed ({e}); using fallback.")
            ref_params = fallback_params_from_corpus(
                src_lines, hin_lines, ft_src, ft_hin, mapping)

    p = ref_params

    # ── Per-pair signals ────────────────────────────────────────────
    print(f"  Computing signals for {N:,} pairs ...", flush=True)

    src_lens = token_lengths(src_lines)
    hin_lens = token_lengths(hin_lines)
    lr       = log_ratios(src_lens, hin_lens)

    cos      = compute_cosines(src_lines, hin_lines, ft_src, ft_hin, mapping)
    logp_N   = compute_length_scores_normal(src_lens, hin_lens, p.mu_lr, p.sigma_lr)
    logp_P   = compute_length_scores_poisson(src_lens, hin_lens, p.lambda_)

    # Z-score all signals against HT reference
    z_cos  = z_score(cos,    p.mu_c,  p.sigma_c)
    z_N    = z_score(logp_N, p.mu_N,  p.sigma_N)
    z_P    = z_score(logp_P, p.mu_P,  p.sigma_P)

    Q_N = combine(z_cos, z_N, alpha)
    Q_P = combine(z_cos, z_P, alpha)

    # ── Smoothing ───────────────────────────────────────────────────
    Qbar_N = smooth_rolling(Q_N, window)
    Qbar_P = smooth_rolling(Q_P, window)

    # ── Segmentation (Normal model) ─────────────────────────────────
    thresh_bad_N = detect_threshold(Qbar_N, k=threshold_k, min_run=min_run)
    cusum_bad_N  = detect_cusum(Q_N, slack_k=slack_k, h_k=h_k)
    lbl_N        = merge_to_label(thresh_bad_N, cusum_bad_N)

    # ── Segmentation (Poisson model) ────────────────────────────────
    thresh_bad_P = detect_threshold(Qbar_P, k=threshold_k, min_run=min_run)
    cusum_bad_P  = detect_cusum(Q_P, slack_k=slack_k, h_k=h_k)
    lbl_P        = merge_to_label(thresh_bad_P, cusum_bad_P)

    # ── Consensus ───────────────────────────────────────────────────
    lbl = consensus(lbl_N, lbl_P)

    # ── Segments from consensus ─────────────────────────────────────
    segments = build_segments(lbl, Q_N, Q_P, cos, lr)

    # ── Breakpoints ─────────────────────────────────────────────────
    bps = extract_breakpoints(segments, src_lines, hin_lines)

    # ── Summary ─────────────────────────────────────────────────────
    counts = {lb: int((lbl == lb).sum()) for lb in ("GOOD", "SUSPECT", "BAD")}
    n_bad_segs  = sum(1 for s in segments if s.label == "BAD")
    n_susp_segs = sum(1 for s in segments if s.label == "SUSPECT")
    n_breaks    = sum(1 for b in bps if b["event"] == "BREAK")
    n_recovers  = sum(1 for b in bps if b["event"] == "RECOVERY")

    print(f"\n  Pair labels (consensus):  "
          f"GOOD={counts['GOOD']:,}  "
          f"SUSPECT={counts['SUSPECT']:,}  "
          f"BAD={counts['BAD']:,}")
    print(f"  Segments: {len(segments)} total  "
          f"({n_bad_segs} BAD, {n_susp_segs} SUSPECT)")
    print(f"  Breakpoints: {n_breaks} BREAK, {n_recovers} RECOVERY")

    if bps:
        print(f"\n  Breakpoints ({len(bps)} total):")
        for bp in bps[:20]:
            print(f"    [{bp['event']:<9}] idx={bp['at_idx']:>5}  "
                  f"{bp['seg_before']} → {bp['seg_after']}")
        if len(bps) > 20:
            print(f"    ... and {len(bps)-20} more (see TSV)")

    # ── Write outputs ───────────────────────────────────────────────
    tag = f"{pair}-{dataset}"
    out_dir.mkdir(parents=True, exist_ok=True)

    p_scores = out_dir / f"{tag}-scores.tsv"
    p_segs   = out_dir / f"{tag}-segments.tsv"
    p_bps    = out_dir / f"{tag}-breakpoints.tsv"

    write_scores(p_scores,
                 src_lines, hin_lines, src_lens, hin_lens, lr,
                 cos, z_cos, logp_N, logp_P,
                 Q_N, Q_P, Qbar_N, Qbar_P,
                 lbl_N, lbl_P, lbl)
    write_segments(p_segs, segments)
    write_breakpoints(p_bps, bps)

    print(f"\n  Saved:")
    print(f"    {p_scores}")
    print(f"    {p_segs}")
    print(f"    {p_bps}")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

ALL_PAIRS    = ["bho-hin", "mag-hin", "mai-hin"]
ALL_DATASETS = ["BMM", "NLLB", "HT"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair",    choices=ALL_PAIRS,    default="mai-hin")
    ap.add_argument("--dataset", choices=ALL_DATASETS, default="BMM")
    ap.add_argument("--all",     action="store_true",
                    help="Run all pair × dataset combinations")
    ap.add_argument("--alpha",   type=float, default=0.4,
                    help="Weight for cosine signal [0..1]; 0 = length-only (default: 0.4)")
    ap.add_argument("--len-only", action="store_true",
                    help="Ignore cosine; equivalent to --alpha 0")
    ap.add_argument("--window",     type=int,   default=7,
                    help="Smoothing window size (default: 7)")
    ap.add_argument("--threshold-k", type=float, default=1.0,
                    help="Threshold method: k·σ below mean is BAD (default: 1.0)")
    ap.add_argument("--min-run",    type=int,   default=3,
                    help="Minimum consecutive BAD pairs to form a segment (default: 3)")
    ap.add_argument("--slack-k",    type=float, default=0.25,
                    help="CUSUM slack as fraction of σ (default: 0.25)")
    ap.add_argument("--h-k",        type=float, default=5.0,
                    help="CUSUM alarm height as multiple of σ (default: 5.0)")
    ap.add_argument("--fallback-ref", action="store_true",
                    help="Use robust self-calibration instead of HT reference")
    ap.add_argument("--out-dir", default="output/alignment-analysis",
                    help="Output directory (default: %(default)s)")
    args = ap.parse_args()

    alpha = 0.0 if args.len_only else args.alpha

    targets = [(p, d) for p in ALL_PAIRS for d in ALL_DATASETS] \
              if args.all else [(args.pair, args.dataset)]

    for pair, dataset in targets:
        analyse(
            pair=pair, dataset=dataset,
            alpha=alpha,
            window=args.window,
            threshold_k=args.threshold_k,
            min_run=args.min_run,
            slack_k=args.slack_k,
            h_k=args.h_k,
            out_dir=Path(args.out_dir),
            use_fallback_ref=args.fallback_ref,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
