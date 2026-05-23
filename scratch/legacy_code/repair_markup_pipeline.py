#!/usr/bin/env python3
"""Generalised markup-format parallel corpus repair pipeline.

Reads parallel corpus files in the ``<<File_name>>`` markup format produced
by the BhaashikSSFPyAPI concatenation scripts, runs DP sentence alignment
with LaBSE, and writes repaired output in multiple formats.

Language identification is **always binary** — restricted to exactly the two
specified languages.  The backend is chosen automatically:

  * Devanagari pairs (bho, hin, mai, mag): rule-based marker detector
  * Other pairs: GlotLID or langid, with per-sentence filtering to only the
    two target codes.

The pipeline works for any language pair as long as:
  1. The input directory contains markup ``.txt`` files (one per language).
  2. LaBSE can score the language (it covers 109 languages out of the box).
  3. A language identifier is available (optional — alignment still works
     without it, just with fewer orientation-fix passes).

Input format (both src and tgt files must have identical line counts)::

    <<File_name=:[[Part-1/Src_Files/1_src.txt]]>>
    sentence 1
    ##:; sentence 2                  ← potentially misaligned
                                     ← blank = padding (count mismatch)
    <<File_name=:[[Part-1/Src_Files/2_src.txt]][PROBLEMATIC_PAIR]>>
    ...

Output (under --output-dir / {src}-{tgt} /)::

    {section}/clean/
        corpus.{src}        ← all repaired source sentences
        corpus.{tgt}        ← all repaired target sentences
        stats.json
    {section}/markup/
        {stem}.{src}.txt    ← markup format, repaired
        {stem}.{tgt}.txt
    {section}/pairs/
        {N:04d}_{src}.txt   ← per-file-pair plain text
        {N:04d}_{tgt}.txt
    {section}/repaired-{stem}.json

Usage::

    # Bhojpuri–Hindi (Part-1 and Part-2):
    python repair_markup_pipeline.py \\
        --src-lang bho --tgt-lang hin \\
        --input-dir input/PV-BMM-Plain-Text/plain-text/bho-hin/concat-with-markup \\
        --output-dir output/repaired-markup

    # Maithili–Hindi:
    python repair_markup_pipeline.py \\
        --src-lang mai --tgt-lang hin \\
        --input-dir input/PV-BMM-Plain-Text/plain-text/mai-hin/concat-with-markup \\
        --output-dir output/repaired-markup

    # Dry-run (statistics only, no repair):
    python repair_markup_pipeline.py --src-lang bho --tgt-lang hin \\
        --input-dir ... --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger("repair_markup")

PROJECT_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Language utilities (local import)
# ---------------------------------------------------------------------------

from bilingual_embeddings.langid.indic_markers import (
    LANG_ALIASES,
    BinaryLangDetector,
    all_aliases,
    canonical_code,
    has_markers,
    make_binary_detector,
)

# ---------------------------------------------------------------------------
# Language identifier selection
# ---------------------------------------------------------------------------

LangIDFn = Callable[[str], Tuple[str, float]]


def _make_langid(
    src_lang: str,
    tgt_lang: str,
    backend: str,
) -> Optional[LangIDFn]:
    """Create a binary language detector restricted to src_lang vs tgt_lang.

    Strategy:
      1. If both languages have Devanagari marker data → rule-based binary
         detector (most accurate for closely related scripts).
      2. Otherwise try the requested backend (glotlid / langid / fasttext),
         wrapping it so it only ever returns src_lang, tgt_lang, or 'unknown'.
      3. If the backend is unavailable or --no-langid was passed → None.
    """
    if backend == "none":
        return None

    # --- Marker-based (Devanagari languages) --------------------------------
    if has_markers(src_lang) and has_markers(tgt_lang):
        try:
            det = make_binary_detector(src_lang, tgt_lang)
            logger.info(
                "Language ID: rule-based marker detector (%s vs %s)",
                src_lang, tgt_lang,
            )
            return det.identify
        except KeyError as e:
            logger.warning("Marker detector unavailable: %s", e)

    # --- Backend-based (other scripts / languages) --------------------------
    src_aliases = set(all_aliases(src_lang))
    tgt_aliases = set(all_aliases(tgt_lang))

    def _wrap(raw_identify):
        """Restrict any LID function to only return src_lang or tgt_lang."""
        def _restricted(text: str) -> Tuple[str, float]:
            lang, conf = raw_identify(text)
            lang_lower = lang.lower().split("_")[0]  # strip script suffix
            if lang_lower in src_aliases or lang_lower == src_lang:
                return (src_lang, conf)
            if lang_lower in tgt_aliases or lang_lower == tgt_lang:
                return (tgt_lang, conf)
            return ("unknown", 0.0)
        return _restricted

    if backend == "glotlid":
        try:
            from bilingual_embeddings.langid.identifier import LanguageIdentifier
            lid = LanguageIdentifier(backend="glotlid")
            logger.info("Language ID: GlotLID (restricted to %s/%s)", src_lang, tgt_lang)
            return _wrap(lid.identify)
        except Exception as e:
            logger.warning("GlotLID unavailable (%s), trying langid.", e)

    if backend in ("langid", "glotlid"):  # fallback chain
        try:
            from bilingual_embeddings.langid.identifier import LanguageIdentifier
            lid = LanguageIdentifier(backend="langid")
            logger.info("Language ID: langid (restricted to %s/%s)", src_lang, tgt_lang)
            return _wrap(lid.identify)
        except Exception as e:
            logger.warning("langid unavailable (%s). Running without language ID.", e)

    if backend == "fasttext":
        try:
            from bilingual_embeddings.langid.identifier import LanguageIdentifier
            lid = LanguageIdentifier(backend="fasttext")
            logger.info("Language ID: FastText (restricted to %s/%s)", src_lang, tgt_lang)
            return _wrap(lid.identify)
        except Exception as e:
            logger.warning("FastText LID unavailable (%s). Running without language ID.", e)

    logger.warning("No language identifier available. Orientation fix disabled.")
    return None


# ---------------------------------------------------------------------------
# Input file discovery
# ---------------------------------------------------------------------------

def discover_file_pairs(
    input_dir: Path,
    src_lang: str,
    tgt_lang: str,
) -> List[Tuple[str, Path, Path]]:
    """Scan *input_dir* for paired markup ``.txt`` files.

    A file is matched to a language when its last dot-separated component
    (before ``.txt``) is any known alias for that language.

    Returns a list of ``(stem, src_path, tgt_path)`` sorted by stem.
    """
    src_suffixes = set(all_aliases(src_lang))
    tgt_suffixes = set(all_aliases(tgt_lang))

    src_files: Dict[str, Path] = {}
    tgt_files: Dict[str, Path] = {}

    for f in sorted(input_dir.glob("*.txt")):
        # f.stem strips the last ".txt"; split once on the last "." to get
        # the language suffix.  e.g. "bmm-parallel-corpus-part1.bho" → stem="bmm-...-part1", suffix="bho"
        parts = f.stem.rsplit(".", 1)
        if len(parts) != 2:
            continue
        stem, lang_suffix = parts
        if lang_suffix in src_suffixes:
            src_files[stem] = f
        elif lang_suffix in tgt_suffixes:
            tgt_files[stem] = f

    common = sorted(set(src_files) & set(tgt_files))
    if not common:
        logger.warning(
            "No paired markup files found in %s for %s/%s.\n"
            "  src suffixes searched: %s\n  tgt suffixes searched: %s\n"
            "  files found: %s",
            input_dir, src_lang, tgt_lang,
            sorted(src_suffixes), sorted(tgt_suffixes),
            [f.name for f in sorted(input_dir.glob("*.txt"))],
        )

    return [(stem, src_files[stem], tgt_files[stem]) for stem in common]


# ---------------------------------------------------------------------------
# Per-pair repair statistics
# ---------------------------------------------------------------------------

@dataclass
class PairRepairStats:
    pair_id: int
    src_file: str
    tgt_file: str
    is_problematic_pair: bool
    flagged_sentences_in: int
    valid_pairs_in: int
    valid_pairs_out: int
    dp_avg_confidence: float = 0.0
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Repair a single file pair
# ---------------------------------------------------------------------------

def repair_file_pair(
    pipeline,
    fp,
) -> Tuple[List[Tuple[str, str]], PairRepairStats]:
    """Run the pipeline on one :class:`MarkupFilePair`. Returns (pairs, stats)."""
    stats = PairRepairStats(
        pair_id=fp.pair_id,
        src_file=fp.bho_file,
        tgt_file=fp.hin_file,
        is_problematic_pair=fp.is_problematic_pair,
        flagged_sentences_in=len(fp.flagged_pairs),
        valid_pairs_in=len(fp.valid_pairs),
        valid_pairs_out=0,
    )

    pairs_in = fp.valid_pairs
    if not pairs_in:
        return [], stats

    try:
        repaired = pipeline.repair(pairs_in)
        stats.valid_pairs_out = len(repaired)
        stats.dp_avg_confidence = pipeline.stats.get("dp_avg_confidence", 0.0) or 0.0
    except Exception as exc:
        logger.warning("Pair %d repair failed: %s", fp.pair_id, exc)
        stats.error = str(exc)
        repaired = pairs_in

    return repaired, stats


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_clean_output(
    all_pairs: List[Tuple[str, str]],
    out_dir: Path,
    src_lang: str,
    tgt_lang: str,
    section: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"corpus.{src_lang}", "w", encoding="utf-8") as fs, \
         open(out_dir / f"corpus.{tgt_lang}", "w", encoding="utf-8") as ft:
        for src, tgt in all_pairs:
            fs.write(src + "\n")
            ft.write(tgt + "\n")
    logger.info("[%s] clean: %d pairs → %s", section, len(all_pairs), out_dir)


def write_markup_output(
    repaired_by_pair: Dict[int, List[Tuple[str, str]]],
    corpus,
    out_dir: Path,
    src_lang: str,
    tgt_lang: str,
    stem: str,
    section: str,
) -> None:
    from bilingual_embeddings.corpus_repair.markup_reader import (
        BOUNDARY_PREFIX, BOUNDARY_CLOSE, BOUNDARY_SUFFIX, PROB_PAIR_FLAG,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    src_lines: List[str] = []
    tgt_lines: List[str] = []

    for fp in corpus.file_pairs:
        flag = PROB_PAIR_FLAG if fp.is_problematic_pair else ""
        src_lines.append(f"{BOUNDARY_PREFIX}{fp.bho_file}{BOUNDARY_CLOSE}{flag}{BOUNDARY_SUFFIX}")
        tgt_lines.append(f"{BOUNDARY_PREFIX}{fp.hin_file}{BOUNDARY_CLOSE}{flag}{BOUNDARY_SUFFIX}")

        for src_text, tgt_text in repaired_by_pair.get(fp.pair_id, []):
            src_lines.append(src_text)
            tgt_lines.append(tgt_text)

    (out_dir / f"{stem}.{src_lang}.txt").write_text(
        "\n".join(src_lines) + "\n", encoding="utf-8"
    )
    (out_dir / f"{stem}.{tgt_lang}.txt").write_text(
        "\n".join(tgt_lines) + "\n", encoding="utf-8"
    )
    total = sum(len(v) for v in repaired_by_pair.values())
    logger.info(
        "[%s] markup: %d file pairs, %d sentences → %s",
        section, len(corpus.file_pairs), total, out_dir,
    )


def write_per_pair_output(
    repaired_by_pair: Dict[int, List[Tuple[str, str]]],
    corpus,
    out_dir: Path,
    src_lang: str,
    tgt_lang: str,
    section: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fp in corpus.file_pairs:
        pairs = repaired_by_pair.get(fp.pair_id, [])
        if not pairs:
            continue
        stem = f"{fp.pair_id:04d}"
        with open(out_dir / f"{stem}_{src_lang}.txt", "w", encoding="utf-8") as fs, \
             open(out_dir / f"{stem}_{tgt_lang}.txt", "w", encoding="utf-8") as ft:
            for src, tgt in pairs:
                fs.write(src + "\n")
                ft.write(tgt + "\n")
    logger.info("[%s] per-pair: %d pairs → %s", section, len(repaired_by_pair), out_dir)


def write_json_output(
    all_stats: List[PairRepairStats],
    repaired_by_pair: Dict[int, List[Tuple[str, str]]],
    corpus,
    src_lang: str,
    tgt_lang: str,
    out_path: Path,
    section: str,
) -> None:
    stats_by_id = {s.pair_id: s for s in all_stats}
    total_in = sum(s.valid_pairs_in for s in all_stats)
    total_out = sum(s.valid_pairs_out for s in all_stats)

    pairs_json = []
    for fp in corpus.file_pairs:
        repaired = repaired_by_pair.get(fp.pair_id, [])
        ps = stats_by_id.get(fp.pair_id)
        pairs_json.append({
            "pair_id": fp.pair_id,
            f"{src_lang}_file": fp.bho_file,
            f"{tgt_lang}_file": fp.hin_file,
            "problematic_file_pair": fp.is_problematic_pair,
            "flagged_sentences_before_repair": ps.flagged_sentences_in if ps else 0,
            "sentence_count_before_repair": ps.valid_pairs_in if ps else 0,
            "sentence_count_after_repair": ps.valid_pairs_out if ps else 0,
            "dp_avg_confidence": ps.dp_avg_confidence if ps else None,
            "repair_error": ps.error if ps else None,
            "sentences": [
                {"line": i + 1, src_lang: src, tgt_lang: tgt}
                for i, (src, tgt) in enumerate(repaired)
            ],
        })

    doc = {
        "metadata": {
            "src_lang": src_lang,
            "tgt_lang": tgt_lang,
            "section": section,
            "generated": str(date.today()),
            "description": (
                f"{src_lang}-{tgt_lang} parallel corpus repaired with DP sentence "
                "alignment (LaBSE scorer) and binary language identification "
                f"({src_lang} vs {tgt_lang}). "
                "##:; sentences from the input were treated as alignment candidates. "
                "Sentence counts may differ from input when the DP aligner "
                "merges, splits, or drops pairs."
            ),
            "pair_count": len(corpus.file_pairs),
            "sentence_count_before_repair": total_in,
            "sentence_count_after_repair": total_out,
            "retention_rate": round(total_out / total_in, 4) if total_in else None,
            "problematic_pair_count": corpus.problematic_pair_count,
            "flagged_sentence_count": corpus.total_flagged,
        },
        "pairs": pairs_json,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
        f.write("\n")
    logger.info("[%s] JSON: %s", section, out_path)


# ---------------------------------------------------------------------------
# Per-section (part/file group) repair
# ---------------------------------------------------------------------------

def repair_section(
    section: str,
    stem: str,
    src_path: Path,
    tgt_path: Path,
    pipeline,
    src_lang: str,
    tgt_lang: str,
    section_out_dir: Path,
    dry_run: bool = False,
) -> None:
    """Parse one pair of markup files, repair, and write all output formats."""
    from bilingual_embeddings.corpus_repair.markup_reader import parse_markup_files

    logger.info("[%s] Parsing %s / %s", section, src_path.name, tgt_path.name)
    corpus = parse_markup_files(src_path, tgt_path, section)
    logger.info(
        "[%s] %d file pairs | %d sentence slots | %d valid | %d flagged | %d problematic",
        section,
        len(corpus.file_pairs),
        corpus.total_sentence_slots,
        corpus.total_valid_pairs,
        corpus.total_flagged,
        corpus.problematic_pair_count,
    )

    if dry_run:
        logger.info("[%s] --dry-run: skipping repair.", section)
        return

    repaired_by_pair: Dict[int, List[Tuple[str, str]]] = {}
    all_stats: List[PairRepairStats] = []
    all_repaired: List[Tuple[str, str]] = []

    n = len(corpus.file_pairs)
    for i, fp in enumerate(corpus.file_pairs):
        if (i + 1) % 50 == 0 or i == n - 1:
            logger.info("[%s] Repairing pair %d / %d …", section, i + 1, n)
        repaired, pstats = repair_file_pair(pipeline, fp)
        repaired_by_pair[fp.pair_id] = repaired
        all_stats.append(pstats)
        all_repaired.extend(repaired)

    total_in = sum(s.valid_pairs_in for s in all_stats)
    logger.info(
        "[%s] Done: %d → %d pairs (%.1f%% retained)",
        section, total_in, len(all_repaired),
        100.0 * len(all_repaired) / max(total_in, 1),
    )

    # 1. Clean parallel text
    write_clean_output(all_repaired, section_out_dir / "clean", src_lang, tgt_lang, section)

    # 2. Markup format
    write_markup_output(
        repaired_by_pair, corpus,
        section_out_dir / "markup", src_lang, tgt_lang, stem, section,
    )

    # 3. Per-file-pair plain text
    write_per_pair_output(repaired_by_pair, corpus, section_out_dir / "pairs", src_lang, tgt_lang, section)

    # 4. Extended JSON
    write_json_output(
        all_stats, repaired_by_pair, corpus,
        src_lang, tgt_lang,
        section_out_dir / f"repaired-{stem}.json",
        section,
    )

    # 5. Pair-level stats
    stats_path = section_out_dir / "clean" / "stats.json"
    stats_path.write_text(
        json.dumps([asdict(s) for s in all_stats], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("[%s] stats → %s", section, stats_path)


# ---------------------------------------------------------------------------
# Pipeline factory
# ---------------------------------------------------------------------------

def build_pipeline(
    src_lang: str,
    tgt_lang: str,
    langid_fn: Optional[LangIDFn],
) -> object:
    from bilingual_embeddings.corpus_repair.pipeline import CorpusRepairPipeline, RepairConfig

    config = RepairConfig()
    config.load({
        "source_lang": src_lang,
        "target_lang": tgt_lang,
        "alignment_method": "dp",
        "similarity_model": "labse",
        "similarity_model_device": "cpu",
        "use_similarity_matching": True,
        "detect_orientation": True,
        "fix_orientation": True,
        "fix_per_line_orientation": langid_fn is not None,
        "remove_noise": True,
        "detect_missing": langid_fn is not None,
        "remove_missing": False,      # keep all pairs, just flag
        "fix_splits": False,          # Devanagari sentence detection unreliable
        "fix_joins": False,
        "realign_pairs": False,       # DP handles this
        "remove_duplicates": False,
        "sentence_splitting": False,
        "download_embeddings": False,
    })

    pipeline = CorpusRepairPipeline(config=config, lang_identifier=langid_fn)

    logger.info("Initialising LaBSE scorer (first call loads the model) …")
    pipeline._init_matcher()

    return pipeline


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--src-lang", required=True, metavar="CODE",
        help="Source language ISO 639-3 code (e.g. bho, mai, mag, en)",
    )
    parser.add_argument(
        "--tgt-lang", required=True, metavar="CODE",
        help="Target language ISO 639-3 code (e.g. hin, mai, en)",
    )
    parser.add_argument(
        "--input-dir", type=Path, required=True, metavar="DIR",
        help="Directory containing paired markup .txt files",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "output" / "repaired-markup",
        metavar="DIR",
        help="Root output directory (default: output/repaired-markup)",
    )
    parser.add_argument(
        "--langid-backend",
        choices=["auto", "markers", "glotlid", "langid", "fasttext", "none"],
        default="auto",
        help=(
            "Language ID backend to restrict classification to src/tgt only. "
            "'auto': markers if available, else glotlid. "
            "'none' / --no-langid: disable. (default: auto)"
        ),
    )
    parser.add_argument(
        "--no-langid", action="store_true",
        help="Disable language identification (shorthand for --langid-backend none)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Parse input and report statistics without running repair",
    )
    args = parser.parse_args()

    # --- Resolve language codes ---
    try:
        src_lang = canonical_code(args.src_lang)
        tgt_lang = canonical_code(args.tgt_lang)
    except ValueError as e:
        parser.error(str(e))

    if src_lang == tgt_lang:
        parser.error("--src-lang and --tgt-lang must be different languages.")

    backend = "none" if args.no_langid else args.langid_backend
    if backend == "auto":
        backend = "markers" if (has_markers(src_lang) and has_markers(tgt_lang)) else "glotlid"

    # Pair label used in output paths
    pair_label = f"{src_lang}-{tgt_lang}"
    output_root = args.output_dir / pair_label

    logger.info("Source lang : %s", src_lang)
    logger.info("Target lang : %s", tgt_lang)
    logger.info("Input dir   : %s", args.input_dir)
    logger.info("Output root : %s", output_root)
    logger.info("LangID      : %s", backend)

    # --- Discover input file pairs ---
    file_triples = discover_file_pairs(args.input_dir, src_lang, tgt_lang)
    if not file_triples:
        logger.error("No matching file pairs found. Exiting.")
        sys.exit(1)

    logger.info("Discovered %d section(s):", len(file_triples))
    for stem, src_f, tgt_f in file_triples:
        logger.info("  %s  ←  %s / %s", stem, src_f.name, tgt_f.name)

    # --- Build pipeline ---
    if not args.dry_run:
        langid_fn = _make_langid(src_lang, tgt_lang, backend)
        pipeline = build_pipeline(src_lang, tgt_lang, langid_fn)
    else:
        pipeline = langid_fn = None

    # --- Process each section ---
    for stem, src_path, tgt_path in file_triples:
        # Use the stem as the section label (e.g. "bmm-parallel-corpus-part1")
        section = stem
        section_out = output_root / stem

        logger.info("=" * 60)
        logger.info("Section: %s → %s", section, section_out)
        logger.info("=" * 60)

        repair_section(
            section=section,
            stem=stem,
            src_path=src_path,
            tgt_path=tgt_path,
            pipeline=pipeline,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            section_out_dir=section_out,
            dry_run=args.dry_run,
        )

    logger.info("Done.")


if __name__ == "__main__":
    main()
