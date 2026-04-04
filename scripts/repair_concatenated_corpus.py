#!/usr/bin/env python3
"""Repair a concatenated parallel corpus using langid + bilingual DP alignment.

For each language pair this script:
1. Reads two concatenated corpus files (source + target) that may contain
   ``<<Domain=:[[...]]>>`` / ``<<File _ name=:[[...]]>>`` markup headers as
   document-boundary markers.
2. Splits the files into chunks at each markup boundary (or fixed-size
   windows when no markup is present).
3. For each chunk: filters by language-ID, then aligns with a DP aligner
   backed by bilingual FastText + Procrustes embeddings.
4. Writes two output files (source and target) with markup preserved, plus
   an optional TSV of aligned pairs.

Usage examples
--------------
# bho-hin PART-1 (markup present)
python scripts/repair_concatenated_corpus.py \\
    --src-file output/PV-BMM-Plain-Text/plain-text/bho-hin/Hi-Bh_Parallel-Corpus_PART-1/corpus.bho \\
    --tgt-file output/PV-BMM-Plain-Text/plain-text/bho-hin/Hi-Bh_Parallel-Corpus_PART-1/corpus.hin \\
    --src-lang bho --tgt-lang hin \\
    --src-emb models/bilingual/bho-hin/fasttext.bho.bin \\
    --tgt-emb models/bilingual/bho-hin/fasttext.hi.bin \\
    --mapping-path models/bilingual/bho-hin/procrustes.bho-hi.npz \\
    --output-dir output/repaired-concat/bho-hin/PART-1

# bho-hin PART-2 (no markup — fixed-size chunks)
python scripts/repair_concatenated_corpus.py \\
    --src-file output/PV-BMM-Plain-Text/plain-text/bho-hin/Hi-Bh_Parallel-Corpus_PART-2/corpus.bho \\
    --tgt-file output/PV-BMM-Plain-Text/plain-text/bho-hin/Hi-Bh_Parallel-Corpus_PART-2/corpus.hin \\
    --src-lang bho --tgt-lang hin \\
    --src-emb models/bilingual/bho-hin/fasttext.bho.bin \\
    --tgt-emb models/bilingual/bho-hin/fasttext.hi.bin \\
    --mapping-path models/bilingual/bho-hin/procrustes.bho-hi.npz \\
    --output-dir output/repaired-concat/bho-hin/PART-2 \\
    --chunk-size 50
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Markup parsing
# ──────────────────────────────────────────────────────────────────────────────

MARKUP_RE = re.compile(r"^<<")


def is_markup(line: str) -> bool:
    return bool(MARKUP_RE.match(line.rstrip()))


# ──────────────────────────────────────────────────────────────────────────────
# Chunk dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    """A single document chunk from the concatenated corpus."""

    # Markup lines that precede this chunk's content (may be empty)
    header_lines: List[str] = field(default_factory=list)
    # Raw content lines (non-markup) from source file
    src_lines: List[str] = field(default_factory=list)
    # Raw content lines (non-markup) from target file
    tgt_lines: List[str] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────────────────────
# File parsing
# ──────────────────────────────────────────────────────────────────────────────

def parse_chunks_with_markup(
    src_path: Path, tgt_path: Path
) -> List[Chunk]:
    """Split two parallel files into chunks at markup boundaries.

    Markup lines (``<<...>>``) are attached to the *next* chunk as its
    ``header_lines``.  Both files must have identical markup lines at the
    same positions.
    """
    src_lines = src_path.read_text(encoding="utf-8").splitlines()
    tgt_lines = tgt_path.read_text(encoding="utf-8").splitlines()

    if len(src_lines) != len(tgt_lines):
        logger.warning(
            "Source (%d) and target (%d) line counts differ — processing %d lines",
            len(src_lines), len(tgt_lines), min(len(src_lines), len(tgt_lines)),
        )
        n = min(len(src_lines), len(tgt_lines))
        src_lines = src_lines[:n]
        tgt_lines = tgt_lines[:n]

    chunks: List[Chunk] = []
    pending_headers: List[str] = []
    cur = Chunk()

    for sl, tl in zip(src_lines, tgt_lines):
        if is_markup(sl):
            # Flush current chunk
            if cur.src_lines:
                chunks.append(cur)
                cur = Chunk()
                pending_headers = []
            pending_headers.append(sl)
        else:
            if pending_headers:
                cur.header_lines = pending_headers[:]
                pending_headers = []
            cur.src_lines.append(sl)
            cur.tgt_lines.append(tl)

    # Last chunk
    if cur.src_lines:
        cur.header_lines = pending_headers if pending_headers else cur.header_lines
        chunks.append(cur)

    logger.info("Parsed %d chunks from markup boundaries.", len(chunks))
    return chunks


def parse_chunks_fixed_size(
    src_path: Path, tgt_path: Path, chunk_size: int
) -> List[Chunk]:
    """Split two parallel files into fixed-size chunks (no markup)."""
    src_lines = src_path.read_text(encoding="utf-8").splitlines()
    tgt_lines = tgt_path.read_text(encoding="utf-8").splitlines()

    if len(src_lines) != len(tgt_lines):
        n = min(len(src_lines), len(tgt_lines))
        logger.warning(
            "Line count mismatch — truncating to %d lines.", n
        )
        src_lines, tgt_lines = src_lines[:n], tgt_lines[:n]

    chunks: List[Chunk] = []
    for i in range(0, len(src_lines), chunk_size):
        c = Chunk(
            src_lines=src_lines[i: i + chunk_size],
            tgt_lines=tgt_lines[i: i + chunk_size],
        )
        chunks.append(c)

    logger.info(
        "Split %d lines into %d fixed-size chunks (size=%d).",
        len(src_lines), len(chunks), chunk_size,
    )
    return chunks


# ──────────────────────────────────────────────────────────────────────────────
# Langid helpers
# ──────────────────────────────────────────────────────────────────────────────

_LANGID_MODEL = None
_LANGDETECT_READY = False
_LANGID_BACKEND = None


def _init_langid():
    global _LANGID_MODEL, _LANGDETECT_READY, _LANGID_BACKEND
    if _LANGID_BACKEND is not None:
        return
    try:
        import langid as _lid
        _LANGID_MODEL = _lid
        _LANGID_BACKEND = "langid"
        logger.info("Using langid backend for language detection.")
        return
    except ImportError:
        pass
    try:
        from langdetect import detect as _ld
        _LANGDETECT_READY = True
        _LANGID_BACKEND = "langdetect"
        logger.info("Using langdetect backend for language detection.")
        return
    except ImportError:
        pass
    logger.warning("No langid backend available — skipping langid filtering.")
    _LANGID_BACKEND = "none"


# BCP-47 / langid code aliases for Indic languages
_LANG_MAP = {
    # Bhojpuri
    "bho": {"bho"},
    # Hindi
    "hin": {"hi", "hin"},
    # Maithili
    "mai": {"mai"},
    # Magahi
    "mag": {"mag"},
}


def _detect_lang(text: str) -> Optional[str]:
    if _LANGID_BACKEND == "langid":
        lang, _ = _LANGID_MODEL.classify(text)
        return lang
    if _LANGID_BACKEND == "langdetect":
        try:
            from langdetect import detect
            return detect(text)
        except Exception:
            return None
    return None


def _lang_matches(detected: Optional[str], expected: str) -> bool:
    """Check if detected language matches expected (with aliases)."""
    if detected is None:
        return True  # no detection → keep
    aliases = _LANG_MAP.get(expected.lower(), {expected.lower()})
    # Direct match
    if detected.lower() in aliases:
        return True
    # All Devanagari scripts: langid often returns 'hi' for any Devanagari
    # For less-resourced Indic languages, accept 'hi' as a proxy
    if detected.lower() == "hi" and expected.lower() in {"bho", "mai", "mag"}:
        return True
    return False


def langid_filter(
    src_lines: List[str],
    tgt_lines: List[str],
    src_lang: str,
    tgt_lang: str,
    min_length: int = 5,
) -> Tuple[List[str], List[str]]:
    """Filter line pairs where langid strongly disagrees with expected language.

    Returns filtered (src_lines, tgt_lines).  Keeps a line pair when:
    - Either line is too short to classify reliably, OR
    - Detected language is consistent with expected (Devanagari scripts get leniency)
    """
    if _LANGID_BACKEND == "none":
        return src_lines, tgt_lines

    filtered_src, filtered_tgt = [], []
    skipped = 0

    for sl, tl in zip(src_lines, tgt_lines):
        sl_s, tl_s = sl.strip(), tl.strip()
        if not sl_s or not tl_s:
            continue
        # Skip very short lines — langid unreliable
        if len(sl_s) < min_length or len(tl_s) < min_length:
            filtered_src.append(sl_s)
            filtered_tgt.append(tl_s)
            continue

        src_det = _detect_lang(sl_s)
        tgt_det = _detect_lang(tl_s)

        src_ok = _lang_matches(src_det, src_lang)
        tgt_ok = _lang_matches(tgt_det, tgt_lang)

        if src_ok and tgt_ok:
            filtered_src.append(sl_s)
            filtered_tgt.append(tl_s)
        else:
            skipped += 1
            logger.debug(
                "Filtered pair (src=%s→%s, tgt=%s→%s): %s || %s",
                src_lang, src_det, tgt_lang, tgt_det,
                sl_s[:60], tl_s[:60],
            )

    if skipped:
        logger.debug("Langid filtered %d pairs from chunk.", skipped)

    return filtered_src, filtered_tgt


# ──────────────────────────────────────────────────────────────────────────────
# Bilingual scorer + DP aligner
# ──────────────────────────────────────────────────────────────────────────────

def build_scorer(
    src_lang: str,
    tgt_lang: str,
    src_emb: str,
    tgt_emb: str,
    mapping_path: str,
):
    """Load BilingualSentenceScorer with pre-trained embeddings and mapping."""
    from bilingual_embeddings.corpus_repair.bilingual_scorer import BilingualSentenceScorer

    scorer = BilingualSentenceScorer(
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        src_emb_path=src_emb,
        tgt_emb_path=tgt_emb,
        mapping_method="orthogonal",
    )
    scorer.load_embeddings()
    scorer.load_mapping(mapping_path)
    logger.info("Bilingual scorer loaded (src=%s, tgt=%s).", src_lang, tgt_lang)
    return scorer


def build_aligner(scorer, gap_penalty: float, merge_penalty: float, split_penalty: float):
    from bilingual_embeddings.corpus_repair.sentence_aligner import DPSentenceAligner

    return DPSentenceAligner(
        scorer=scorer,
        gap_penalty=gap_penalty,
        merge_penalty=merge_penalty,
        split_penalty=split_penalty,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Per-chunk processing
# ──────────────────────────────────────────────────────────────────────────────

def process_chunk(
    chunk: Chunk,
    src_lang: str,
    tgt_lang: str,
    aligner,
    min_score: float,
    langid_enabled: bool,
) -> Tuple[List[str], List[str], dict]:
    """Process one chunk: langid filter → DP align → collect pairs.

    Returns (src_pairs, tgt_pairs, stats_dict).
    """
    src_raw = [l.strip() for l in chunk.src_lines if l.strip()]
    tgt_raw = [l.strip() for l in chunk.tgt_lines if l.strip()]

    if not src_raw or not tgt_raw:
        return [], [], {"input_src": 0, "input_tgt": 0, "aligned": 0, "filtered_langid": 0}

    n_before = len(src_raw)

    # Langid filter
    if langid_enabled:
        src_filtered, tgt_filtered = langid_filter(
            src_raw, tgt_raw, src_lang, tgt_lang
        )
    else:
        src_filtered, tgt_filtered = src_raw, tgt_raw

    n_after_langid = len(src_filtered)
    filtered_by_langid = n_before - n_after_langid

    if not src_filtered or not tgt_filtered:
        return [], [], {
            "input_src": n_before,
            "input_tgt": len(tgt_raw),
            "aligned": 0,
            "filtered_langid": filtered_by_langid,
        }

    # DP alignment
    result = aligner.align(src_filtered, tgt_filtered)

    # Collect pairs above score threshold
    src_pairs, tgt_pairs = [], []
    for (s, t), score in zip(result.pairs, result.confidence_scores):
        if score >= min_score:
            src_pairs.append(s)
            tgt_pairs.append(t)

    stats = {
        "input_src": n_before,
        "input_tgt": len(tgt_raw),
        "filtered_langid": filtered_by_langid,
        "aligned": len(src_pairs),
        "low_confidence_dropped": len(result.pairs) - len(src_pairs),
        "unmatched_src": len(result.unmatched_source),
        "unmatched_tgt": len(result.unmatched_target),
        "reversed_blocks": result.reversed_blocks,
        "avg_score": float(np.mean(result.confidence_scores)) if result.confidence_scores else 0.0,
    }
    return src_pairs, tgt_pairs, stats


# ──────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> None:
    src_path = Path(args.src_file)
    tgt_path = Path(args.tgt_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine output file names — derive from input filename
    # e.g. "bmm-parallel-corpus-part1.bho.txt" → "bmm-parallel-corpus-part1-repaired.bho.txt"
    def _repaired_name(p: Path) -> str:
        name = p.name  # e.g. "bmm-parallel-corpus-part1.bho.txt"
        # Insert "-repaired" before the first dot
        dot_idx = name.index(".")
        return name[:dot_idx] + "-repaired" + name[dot_idx:]

    out_src = output_dir / _repaired_name(src_path)
    out_tgt = output_dir / _repaired_name(tgt_path)
    out_tsv = output_dir / (src_path.name.split(".")[0] + "-repaired.tsv") if args.tsv else None

    logger.info("Source: %s", src_path)
    logger.info("Target: %s", tgt_path)
    logger.info("Output dir: %s", output_dir)

    # Parse chunks
    has_markup = _has_markup(src_path)
    if has_markup:
        logger.info("Markup detected — splitting at document boundaries.")
        chunks = parse_chunks_with_markup(src_path, tgt_path)
    else:
        logger.info("No markup — splitting into fixed chunks of %d lines.", args.chunk_size)
        chunks = parse_chunks_fixed_size(src_path, tgt_path, args.chunk_size)

    # Load scorer and aligner
    scorer = build_scorer(
        src_lang=args.src_lang,
        tgt_lang=args.tgt_lang,
        src_emb=args.src_emb,
        tgt_emb=args.tgt_emb,
        mapping_path=args.mapping_path,
    )
    aligner = build_aligner(
        scorer,
        gap_penalty=args.gap_penalty,
        merge_penalty=args.merge_penalty,
        split_penalty=args.split_penalty,
    )

    # Init langid
    if args.langid:
        _init_langid()
    langid_enabled = args.langid and _LANGID_BACKEND != "none"

    # Process chunks
    all_src_out: List[str] = []
    all_tgt_out: List[str] = []
    all_headers: List[List[str]] = []     # headers[i] = headers for output block i
    all_pairs_per_block: List[Tuple[List[str], List[str]]] = []

    total_stats = {
        "chunks": 0,
        "input_src": 0,
        "input_tgt": 0,
        "filtered_langid": 0,
        "aligned": 0,
        "low_confidence_dropped": 0,
        "unmatched_src": 0,
        "unmatched_tgt": 0,
        "reversed_blocks": 0,
    }

    for idx, chunk in enumerate(chunks):
        if idx % 100 == 0:
            logger.info(
                "Processing chunk %d / %d ...", idx + 1, len(chunks)
            )
        src_pairs, tgt_pairs, stats = process_chunk(
            chunk, args.src_lang, args.tgt_lang,
            aligner, args.min_score, langid_enabled,
        )

        if src_pairs:
            all_headers.append(chunk.header_lines)
            all_pairs_per_block.append((src_pairs, tgt_pairs))

        for k in ("input_src", "input_tgt", "filtered_langid", "aligned",
                  "low_confidence_dropped", "unmatched_src", "unmatched_tgt",
                  "reversed_blocks"):
            total_stats[k] = total_stats.get(k, 0) + stats.get(k, 0)
        total_stats["chunks"] += 1

    # Write output files
    with out_src.open("w", encoding="utf-8") as fs, \
         out_tgt.open("w", encoding="utf-8") as ft:

        tsv_fh = out_tsv.open("w", encoding="utf-8") if out_tsv else None

        for headers, (src_pairs, tgt_pairs) in zip(all_headers, all_pairs_per_block):
            # Write markup headers
            for h in headers:
                fs.write(h + "\n")
                ft.write(h + "\n")
            # Write aligned pairs
            for s, t in zip(src_pairs, tgt_pairs):
                fs.write(s + "\n")
                ft.write(t + "\n")
                if tsv_fh:
                    tsv_fh.write(s.replace("\t", " ") + "\t" + t.replace("\t", " ") + "\n")

        if tsv_fh:
            tsv_fh.close()

    # Print summary
    logger.info("=" * 60)
    logger.info("REPAIR COMPLETE")
    logger.info("  Chunks processed  : %d", total_stats["chunks"])
    logger.info("  Input src lines   : %d", total_stats["input_src"])
    logger.info("  Input tgt lines   : %d", total_stats["input_tgt"])
    logger.info("  Filtered (langid) : %d", total_stats["filtered_langid"])
    logger.info("  Aligned pairs out : %d", total_stats["aligned"])
    logger.info("  Low-conf dropped  : %d", total_stats["low_confidence_dropped"])
    logger.info("  Unmatched src     : %d", total_stats["unmatched_src"])
    logger.info("  Unmatched tgt     : %d", total_stats["unmatched_tgt"])
    logger.info("  Reversed blocks   : %d", total_stats["reversed_blocks"])
    logger.info("  Output src        : %s (%d lines)", out_src, _count_nonmarkup(out_src))
    logger.info("  Output tgt        : %s", out_tgt)
    if out_tsv:
        logger.info("  TSV               : %s", out_tsv)
    logger.info("=" * 60)


def _has_markup(path: Path) -> bool:
    """Return True if any of the first 20 non-empty lines is a markup header."""
    count = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                if is_markup(line):
                    return True
                count += 1
                if count >= 20:
                    return False
    return False


def _count_nonmarkup(path: Path) -> int:
    count = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip() and not is_markup(line):
                count += 1
    return count


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Repair a concatenated parallel corpus using langid + "
            "bilingual DP alignment."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Input / output
    parser.add_argument("--src-file", required=True, help="Source-language concatenated corpus file")
    parser.add_argument("--tgt-file", required=True, help="Target-language concatenated corpus file")
    parser.add_argument("--src-lang", required=True, help="Source language code (e.g. bho, mag, mai)")
    parser.add_argument("--tgt-lang", required=True, help="Target language code (e.g. hin)")
    parser.add_argument("--output-dir", required=True, help="Directory for output files")
    parser.add_argument("--tsv", action="store_true", help="Also write a tab-separated (src\\ttgt) output file")

    # Embeddings
    parser.add_argument("--src-emb", required=True, help="Source-language FastText .bin model")
    parser.add_argument("--tgt-emb", required=True, help="Target-language FastText .bin model")
    parser.add_argument("--mapping-path", required=True, help="Procrustes mapping .npz file")

    # Chunking
    parser.add_argument(
        "--chunk-size", type=int, default=50,
        help="Chunk size (lines) when no markup is present in the corpus",
    )

    # Langid
    parser.add_argument("--no-langid", dest="langid", action="store_false",
                        help="Disable language-ID filtering")
    parser.set_defaults(langid=True)

    # DP alignment tuning
    parser.add_argument("--gap-penalty", type=float, default=0.3,
                        help="DP gap penalty (skip a sentence on either side)")
    parser.add_argument("--merge-penalty", type=float, default=0.1,
                        help="DP merge penalty (2:1 alignment)")
    parser.add_argument("--split-penalty", type=float, default=0.1,
                        help="DP split penalty (1:2 alignment)")
    parser.add_argument("--min-score", type=float, default=0.3,
                        help="Minimum alignment score to include a pair in output")

    # Verbosity
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable DEBUG logging")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    run(args)


if __name__ == "__main__":
    main()
