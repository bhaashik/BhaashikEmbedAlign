#!/usr/bin/env python3
"""Normalize repair-pipeline evaluation step directories for sacrebleu evaluation.

For each step directory under output/repair-eval-data/:
  1. Collect sentences:
     - Individual-file steps (1, 2): pair files by numeric prefix, concatenate in order
     - Step 2 specifically: extract plain sentences from SSF/XML word-alignment format
     - Already-concatenated steps (3-5): read directly
  2. Safe-clean (pairwise, preserving source-target alignment):
     - Remove blank pairs
     - Remove markup header pairs  (<<...>>)
     - Remove language-name header pairs  (Bhojpuri / Hindi / Magahi / Maithili as sole content)
     - Remove consecutive duplicate pairs
  3. Match line count to the reference (final-combined-renamed):
     - If more lines than reference  → truncate to reference count
     - If fewer lines than reference → pad with empty lines at the end
  4. Write to  output/repair-eval-normalized/{step_name}/{ref_subdir}/{ref_filename}

Usage
-----
python scripts/normalize_eval_steps.py          # process all steps
python scripts/normalize_eval_steps.py --dry-run
python scripts/normalize_eval_steps.py --steps step-1 step-3
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logging.basicConfig(format="%(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

PROJECT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT / "output" / "repair-eval-data"
REFERENCE_DIR = EVAL_DIR / "final-combined-renamed"
OUT_DIR = PROJECT / "output" / "repair-eval-normalized"

# ─────────────────────────────────────────────────────────────────────────────
# Reference structure  (defines output naming and target line counts)
# key  = logical name used throughout this script
# value = (src_ref_path, tgt_ref_path)
# ─────────────────────────────────────────────────────────────────────────────

REFERENCE_FILES: Dict[str, Tuple[Path, Path]] = {
    "bho-hin/Part-1": (
        REFERENCE_DIR / "bho-hin" / "Part-1" / "bho-hin-part-1.bho.txt",
        REFERENCE_DIR / "bho-hin" / "Part-1" / "bho-hin-part-1.hin.txt",
    ),
    "bho-hin/Part-2": (
        REFERENCE_DIR / "bho-hin" / "Part-2" / "bho-hin-part-2.bho",
        REFERENCE_DIR / "bho-hin" / "Part-2" / "bho-hin-part-2.hin",
    ),
    "mag-hin": (
        REFERENCE_DIR / "mag-hin" / "mag-hin.mag",
        REFERENCE_DIR / "mag-hin" / "mag-hin.hin",
    ),
    "mai-hin": (
        REFERENCE_DIR / "mai-hin" / "mai-hin.mai",
        REFERENCE_DIR / "mai-hin" / "mai-hin.hin",
    ),
}

# Output naming: always use .txt extension for consistency
OUTPUT_NAMES: Dict[str, Tuple[str, str]] = {
    "bho-hin/Part-1": ("bho-hin-part-1.bho.txt", "bho-hin-part-1.hin.txt"),
    "bho-hin/Part-2": ("bho-hin-part-2.bho.txt", "bho-hin-part-2.hin.txt"),
    "mag-hin":        ("mag-hin.mag.txt",          "mag-hin.hin.txt"),
    "mai-hin":        ("mai-hin.mai.txt",           "mai-hin.hin.txt"),
}

# Language name headers to strip (first line of individual files)
LANG_HEADERS = {"bhojpuri", "hindi", "magahi", "maithili", "magahai", "maghai"}

# ─────────────────────────────────────────────────────────────────────────────
# Reference counts
# ─────────────────────────────────────────────────────────────────────────────

def load_reference_counts() -> Dict[str, int]:
    """Return {key: target_line_count} using min(src_count, tgt_count)."""
    counts = {}
    for key, (src_p, tgt_p) in REFERENCE_FILES.items():
        src_n = len(src_p.read_text(encoding="utf-8").splitlines())
        tgt_n = len(tgt_p.read_text(encoding="utf-8").splitlines())
        counts[key] = min(src_n, tgt_n)
        log.info("Reference %-20s : src=%d  tgt=%d  → target=%d", key, src_n, tgt_n, counts[key])
    return counts

# ─────────────────────────────────────────────────────────────────────────────
# Individual-file helpers
# ─────────────────────────────────────────────────────────────────────────────

def _numeric_prefix(name: str) -> int:
    m = re.match(r"(\d+)", name)
    return int(m.group(1)) if m else 0


def _matched_file_pairs(
    src_dir: Path, tgt_dir: Path,
    src_suffix_pat: str = r"\d+.*\.txt$",
    tgt_suffix_pat: str = r"\d+.*\.txt$",
    exclude_pat: str = r"\.wx\.",
) -> List[Tuple[Path, Path]]:
    """Return [(src_file, tgt_file)] sorted by numeric prefix, pairing by number."""
    def eligible(f: Path, pat: str) -> bool:
        return bool(re.search(pat, f.name)) and not re.search(exclude_pat, f.name)

    src_map = {_numeric_prefix(f.name): f
               for f in src_dir.iterdir()
               if f.is_file() and eligible(f, src_suffix_pat)}
    tgt_map = {_numeric_prefix(f.name): f
               for f in tgt_dir.iterdir()
               if f.is_file() and eligible(f, tgt_suffix_pat)}

    common = sorted(set(src_map) & set(tgt_map))
    pairs = [(src_map[n], tgt_map[n]) for n in common]
    log.debug("  %d common file pairs (src_only=%d, tgt_only=%d)",
              len(pairs), len(set(src_map) - set(tgt_map)), len(set(tgt_map) - set(src_map)))
    return pairs


def read_plain_individual_files(
    src_dir: Path, tgt_dir: Path, has_lang_header: bool = False
) -> Tuple[List[str], List[str]]:
    """Concatenate matched plain-text individual files in numeric order."""
    src_lines, tgt_lines = [], []
    for src_f, tgt_f in _matched_file_pairs(src_dir, tgt_dir):
        src_raw = src_f.read_text(encoding="utf-8").splitlines()
        tgt_raw = tgt_f.read_text(encoding="utf-8").splitlines()
        if has_lang_header:
            # Strip the first non-empty line if it's a language name
            if src_raw and src_raw[0].strip().lower() in LANG_HEADERS:
                src_raw = src_raw[1:]
            if tgt_raw and tgt_raw[0].strip().lower() in LANG_HEADERS:
                tgt_raw = tgt_raw[1:]
        # Zip to keep only matched-length portions
        for s, t in zip(src_raw, tgt_raw):
            src_lines.append(s)
            tgt_lines.append(t)
    return src_lines, tgt_lines

# ─────────────────────────────────────────────────────────────────────────────
# SSF/XML sentence extraction  (step 2)
# ─────────────────────────────────────────────────────────────────────────────

def _extract_ssf_sentences(path: Path) -> List[str]:
    """Extract plain sentences from SSF word-alignment XML format.

    SSF format:
        <Sentence id='...'>
        1   word   <fs name='word' alignedTo='...'>
        ...
        </Sentence>
    """
    sentences: List[str] = []
    current_words: List[str] = []

    def flush():
        if current_words:
            sentences.append(" ".join(current_words))
        current_words.clear()

    with path.open(encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("<Sentence"):
                flush()
            elif line.startswith("</Sentence") or line.startswith("</document"):
                flush()
            elif line.startswith("<"):
                # Other XML tag — skip
                continue
            else:
                # Word line: "id\tword\t<fs ...>" or "id\tword"
                parts = line.split("\t")
                if len(parts) >= 2:
                    word = parts[1].strip()
                    # Skip if word itself looks like a tag
                    if word and not word.startswith("<"):
                        current_words.append(word)
    flush()
    return sentences


def read_ssf_individual_files(
    src_dir: Path, tgt_dir: Path
) -> Tuple[List[str], List[str]]:
    """Read step-2 SSF files, extract sentences, pair by file number."""
    src_lines, tgt_lines = [], []
    for src_f, tgt_f in _matched_file_pairs(src_dir, tgt_dir):
        src_sents = _extract_ssf_sentences(src_f)
        tgt_sents = _extract_ssf_sentences(tgt_f)
        for s, t in zip(src_sents, tgt_sents):
            src_lines.append(s)
            tgt_lines.append(t)
    return src_lines, tgt_lines

# ─────────────────────────────────────────────────────────────────────────────
# Plain concatenated file reader (steps 3-5)
# ─────────────────────────────────────────────────────────────────────────────

def read_concatenated(src_path: Path, tgt_path: Path) -> Tuple[List[str], List[str]]:
    src = src_path.read_text(encoding="utf-8").splitlines()
    tgt = tgt_path.read_text(encoding="utf-8").splitlines()
    # Truncate to min in case of any mismatch
    n = min(len(src), len(tgt))
    if len(src) != len(tgt):
        log.warning("  Line count mismatch: src=%d tgt=%d — truncating to %d", len(src), len(tgt), n)
    return src[:n], tgt[:n]

# ─────────────────────────────────────────────────────────────────────────────
# Safe cleaning
# ─────────────────────────────────────────────────────────────────────────────

_MARKUP_RE = re.compile(r"^<<")


def safe_clean(
    src_lines: List[str], tgt_lines: List[str]
) -> Tuple[List[str], List[str]]:
    """Remove blank pairs, markup pairs, language-name pairs, consecutive duplicates."""
    assert len(src_lines) == len(tgt_lines)

    out_src: List[str] = []
    out_tgt: List[str] = []
    prev = (None, None)

    for s, t in zip(src_lines, tgt_lines):
        ss, ts = s.strip(), t.strip()

        # Skip blank pairs
        if not ss and not ts:
            continue

        # Skip markup header pairs
        if _MARKUP_RE.match(ss) and _MARKUP_RE.match(ts):
            continue

        # Skip language-name-only pairs
        if ss.lower() in LANG_HEADERS and ts.lower() in LANG_HEADERS:
            continue

        # Skip consecutive exact duplicates
        if (ss, ts) == prev:
            continue

        out_src.append(ss)
        out_tgt.append(ts)
        prev = (ss, ts)

    return out_src, out_tgt

# ─────────────────────────────────────────────────────────────────────────────
# Line-count matching
# ─────────────────────────────────────────────────────────────────────────────

def match_count(
    src_lines: List[str], tgt_lines: List[str], target: int
) -> Tuple[List[str], List[str]]:
    assert len(src_lines) == len(tgt_lines)
    n = len(src_lines)
    if n > target:
        log.info("    Truncating %d → %d lines (-%d)", n, target, n - target)
        return src_lines[:target], tgt_lines[:target]
    elif n < target:
        pad = target - n
        log.info("    Padding %d → %d lines (+%d empty)", n, target, pad)
        return src_lines + [""] * pad, tgt_lines + [""] * pad
    return src_lines, tgt_lines

# ─────────────────────────────────────────────────────────────────────────────
# Write output
# ─────────────────────────────────────────────────────────────────────────────

def write_pair(
    step_out_dir: Path,
    key: str,
    src_lines: List[str],
    tgt_lines: List[str],
    dry_run: bool,
) -> None:
    src_name, tgt_name = OUTPUT_NAMES[key]
    sub = Path(key)   # e.g. bho-hin/Part-1 or mag-hin
    out_src = step_out_dir / sub / src_name
    out_tgt = step_out_dir / sub / tgt_name

    log.info("    Writing %d lines → %s", len(src_lines), out_src)

    if not dry_run:
        out_src.parent.mkdir(parents=True, exist_ok=True)
        out_src.write_text("\n".join(src_lines) + "\n", encoding="utf-8")
        out_tgt.write_text("\n".join(tgt_lines) + "\n", encoding="utf-8")

# ─────────────────────────────────────────────────────────────────────────────
# Step configurations
# ─────────────────────────────────────────────────────────────────────────────

def process_step_1(step_dir: Path, ref_counts: Dict[str, int],
                   step_out: Path, dry_run: bool) -> None:
    """tf-idf-aryan-repaired-step-1: individual plain-text files, all 3 pairs."""

    configs = [
        # (key, src_subdir, tgt_subdir, has_lang_header)
        ("bho-hin/Part-1",
         step_dir / "bho-hin" / "Hi-Bh_Parallel-Corpus_PART-1" / "Bhojpuri_Files",
         step_dir / "bho-hin" / "Hi-Bh_Parallel-Corpus_PART-1" / "Hindi_Files",
         False),
        ("bho-hin/Part-2",
         step_dir / "bho-hin" / "Hi-Bh_Parallel-Corpus_PART-2" / "Bhojpuri_Files",
         step_dir / "bho-hin" / "Hi-Bh_Parallel-Corpus_PART-2" / "Hindi_Files",
         False),
        ("mag-hin",
         step_dir / "mag-hin" / "Maghai",
         step_dir / "mag-hin" / "Hindi",
         True),   # has "Magahi" / "Hindi" header on first line
        ("mai-hin",
         step_dir / "mai-hin" / "maithili",
         step_dir / "mai-hin" / "hindi",
         False),
    ]

    for key, src_d, tgt_d, has_header in configs:
        log.info("  [step-1] %s", key)
        src, tgt = read_plain_individual_files(src_d, tgt_d, has_lang_header=has_header)
        log.info("    Raw after concat: %d pairs", len(src))
        src, tgt = safe_clean(src, tgt)
        log.info("    After clean: %d pairs", len(src))
        src, tgt = match_count(src, tgt, ref_counts[key])
        write_pair(step_out, key, src, tgt, dry_run)


def process_step_2(step_dir: Path, ref_counts: Dict[str, int],
                   step_out: Path, dry_run: bool) -> None:
    """if-idf-problematic-markers-step-2: SSF/XML, bho-hin Part-1 only."""

    key = "bho-hin/Part-1"
    src_d = step_dir / "bho-hin" / "Hi-Bh_Parallel-Corpus_PART-1" / "Bhojpuri_Files"
    tgt_d = step_dir / "bho-hin" / "Hi-Bh_Parallel-Corpus_PART-1" / "Hindi_Files"

    log.info("  [step-2] %s (SSF extraction)", key)
    src, tgt = read_ssf_individual_files(src_d, tgt_d)
    log.info("    Raw after SSF extraction: %d sentences", len(src))
    src, tgt = safe_clean(src, tgt)
    log.info("    After clean: %d pairs", len(src))
    src, tgt = match_count(src, tgt, ref_counts[key])
    write_pair(step_out, key, src, tgt, dry_run)


def _concat_step_standard(step_dir: Path, ref_counts: Dict[str, int],
                           step_out: Path, dry_run: bool,
                           step_label: str,
                           pairs: List[Tuple[str, Path, Path]]) -> None:
    """Generic handler for already-concatenated plain-text steps."""
    for key, src_p, tgt_p in pairs:
        if not src_p.exists() or not tgt_p.exists():
            log.warning("  [%s] %s — source or target missing, skipping", step_label, key)
            continue
        log.info("  [%s] %s", step_label, key)
        src, tgt = read_concatenated(src_p, tgt_p)
        log.info("    Raw: %d pairs", len(src))
        src, tgt = safe_clean(src, tgt)
        log.info("    After clean: %d pairs", len(src))
        src, tgt = match_count(src, tgt, ref_counts[key])
        write_pair(step_out, key, src, tgt, dry_run)


def process_step_3(step_dir: Path, ref_counts: Dict[str, int],
                   step_out: Path, dry_run: bool) -> None:
    """repaired-noisy-step-3: concatenated, bho-hin only."""
    d = step_dir / "bho-hin"
    _concat_step_standard(step_dir, ref_counts, step_out, dry_run, "step-3", [
        ("bho-hin/Part-1",
         d / "PART-1" / "bho-hin.bho.txt",
         d / "PART-1" / "bho-hin.hin.txt"),
        ("bho-hin/Part-2",
         d / "PART-2" / "bho-hin.bho.txt",
         d / "PART-2" / "bho-hin.hin.txt"),
    ])


def process_step_4(step_dir: Path, ref_counts: Dict[str, int],
                   step_out: Path, dry_run: bool) -> None:
    """repaired-step-4: concatenated, bho-hin only."""
    d = step_dir / "bho-hin"
    _concat_step_standard(step_dir, ref_counts, step_out, dry_run, "step-4", [
        ("bho-hin/Part-1",
         d / "PART-1" / "bho-hin.bho.txt",
         d / "PART-1" / "bho-hin.hin.txt"),
        ("bho-hin/Part-2",
         d / "PART-2" / "bho-hin.bho.txt",
         d / "PART-2" / "bho-hin.hin.txt"),
    ])


def process_step_4_concat(step_dir: Path, ref_counts: Dict[str, int],
                           step_out: Path, dry_run: bool) -> None:
    """repaired-concat-step-4: concatenated with markup headers, bho-hin only."""
    d = step_dir / "bho-hin"
    _concat_step_standard(step_dir, ref_counts, step_out, dry_run, "step-4-concat", [
        ("bho-hin/Part-1",
         d / "PART-1" / "bmm-parallel-corpus-part1-repaired.bho.txt",
         d / "PART-1" / "bmm-parallel-corpus-part1-repaired.hi.txt"),
        ("bho-hin/Part-2",
         d / "PART-2" / "bmm-parallel-corpus-part2-repaired.bho.txt",
         d / "PART-2" / "bmm-parallel-corpus-part2-repaired.hi.txt"),
    ])


def process_step_5(step_dir: Path, ref_counts: Dict[str, int],
                   step_out: Path, dry_run: bool) -> None:
    """repaired-dp-step-5: concatenated, all 3 pairs."""
    _concat_step_standard(step_dir, ref_counts, step_out, dry_run, "step-5", [
        ("bho-hin/Part-1",
         step_dir / "bho-hin" / "PART-1" / "bho-hin.bho.txt",
         step_dir / "bho-hin" / "PART-1" / "bho-hin.hin.txt"),
        ("bho-hin/Part-2",
         step_dir / "bho-hin" / "PART-2" / "bho-hin.bho.txt",
         step_dir / "bho-hin" / "PART-2" / "bho-hin.hin.txt"),
        ("mag-hin",
         step_dir / "mag-hin" / "mag-hin.mag.txt",
         step_dir / "mag-hin" / "mag-hin.hin.txt"),
        ("mai-hin",
         step_dir / "mai-hin" / "mai-hin.mai.txt",
         step_dir / "mai-hin" / "mai-hin.hin.txt"),
    ])

# ─────────────────────────────────────────────────────────────────────────────
# Step registry
# ─────────────────────────────────────────────────────────────────────────────

STEPS = {
    "step-1":        ("tf-idf-aryan-repaired-step-1",        process_step_1),
    "step-2":        ("if-idf-problematic-markers-step-2",   process_step_2),
    "step-3":        ("repaired-noisy-step-3",               process_step_3),
    "step-4":        ("repaired-step-4",                     process_step_4),
    "step-4-concat": ("repaired-concat-step-4",              process_step_4_concat),
    "step-5":        ("repaired-dp-step-5",                  process_step_5),
}

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize repair eval steps to uniform structure for sacrebleu evaluation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--steps", nargs="+", choices=list(STEPS), default=list(STEPS),
        help="Which steps to process (default: all)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print plan without writing any files",
    )
    parser.add_argument(
        "--out-dir", default=str(OUT_DIR),
        help="Output root directory",
    )
    args = parser.parse_args()

    if args.dry_run:
        log.info("DRY RUN — no files will be written")

    out_root = Path(args.out_dir)

    log.info("Loading reference counts from %s", REFERENCE_DIR)
    ref_counts = load_reference_counts()

    for step_name in args.steps:
        dir_name, processor = STEPS[step_name]
        step_dir = EVAL_DIR / dir_name
        step_out = out_root / step_name

        if not step_dir.exists():
            log.warning("Step dir not found, skipping: %s", step_dir)
            continue

        log.info("=" * 60)
        log.info("Processing %s  →  %s", step_name, step_out)
        processor(step_dir, ref_counts, step_out, args.dry_run)

    log.info("=" * 60)
    log.info("Done. Normalized output in: %s", out_root)

    if not args.dry_run:
        _print_summary(out_root, ref_counts, args.steps)


def _print_summary(out_root: Path, ref_counts: Dict[str, int],
                   step_names: List[str]) -> None:
    """Print a table of output line counts vs reference."""
    print("\n" + "=" * 72)
    print(f"{'Step':<18} {'Pair':<18} {'Lines':>8}  {'Reference':>10}  {'Status'}")
    print("-" * 72)
    for step_name in step_names:
        _, src_name = OUTPUT_NAMES["bho-hin/Part-1"]  # just for illustration
        for key in REFERENCE_FILES:
            src_name, tgt_name = OUTPUT_NAMES[key]
            sub = Path(key)
            src_p = out_root / step_name / sub / src_name
            if not src_p.exists():
                continue
            n = len(src_p.read_text(encoding="utf-8").splitlines())
            ref = ref_counts[key]
            status = "OK" if n == ref else f"OFF by {n-ref:+d}"
            print(f"{step_name:<18} {key:<18} {n:>8}  {ref:>10}  {status}")
    print("=" * 72)


if __name__ == "__main__":
    main()
