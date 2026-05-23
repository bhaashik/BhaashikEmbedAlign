"""CLI for the parallel corpora repair pipeline.

Provides the ``biembed-repair-corpus`` command which wraps
:class:`~bilingual_embeddings.corpus_repair.pipeline.CorpusRepairPipeline`
with rich argument handling, directory discovery, and interactive
confirmation.
"""

import argparse
import glob as globmod
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from bilingual_embeddings.corpus_repair.pipeline import (
    CorpusRepairPipeline,
    RepairConfig,
)
from bilingual_embeddings.utils.logging import setup_logger

logger = logging.getLogger(__name__)

# Default boundary marker for missing translations
DEFAULT_MISSING_MARKER = "<<<MISSING_TRANSLATION>>>"

# ---------------------------------------------------------------------------
# Language code aliases  (short ↔ long forms used in filenames)
# ---------------------------------------------------------------------------

_LANG_ALIASES: Dict[str, List[str]] = {
    "bho": ["bh", "bho", "bhojpuri"],
    "hin": ["hi", "hin", "hindi"],
    "mai": ["mai", "mt", "maithili"],
    "mag": ["mag", "mg", "magahi"],
    "en": ["en", "eng", "english"],
    "bn": ["bn", "ben", "bangla", "bengali"],
    "ur": ["ur", "urd", "urdu"],
    "ne": ["ne", "nep", "nepali"],
    "pa": ["pa", "pan", "punjabi"],
    "mr": ["mr", "mar", "marathi"],
    "gu": ["gu", "guj", "gujarati"],
    "ta": ["ta", "tam", "tamil"],
    "te": ["te", "tel", "telugu"],
    "kn": ["kn", "kan", "kannada"],
    "ml": ["ml", "mal", "malayalam"],
    "or": ["or", "ori", "odia"],
    "sa": ["sa", "san", "sanskrit"],
}


def _all_codes_for(lang: str) -> List[str]:
    """Return all known aliases for a language code, including itself."""
    lang_lower = lang.lower()
    for canonical, aliases in _LANG_ALIASES.items():
        if lang_lower in aliases or lang_lower == canonical:
            return aliases
    # Unknown language – just return the code itself
    return [lang_lower]


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="biembed-repair-corpus",
        description=(
            "Detect and repair corrupted parallel corpora. "
            "Supports single files, multiple files, and recursive "
            "directory processing with automatic language-pair discovery."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  # Single file\n"
            "  biembed-repair-corpus -i corpus.txt -s en -t hi\n\n"
            "  # Multiple files\n"
            "  biembed-repair-corpus -i file1.txt file2.txt -s en -t hi\n\n"
            "  # Directory (recursive, auto-pairs across subdirectories)\n"
            "  biembed-repair-corpus -d ./corpora/ -s bho -t hin\n\n"
            "  # Directory with merged output (single file per language)\n"
            "  biembed-repair-corpus -d ./corpora/ -s bho -t hin --merge\n\n"
            "  # Dry run with verbose output\n"
            "  biembed-repair-corpus -d ./corpora/ -s en -t hi --dry-run -v\n\n"
            "  # Disable similarity, keep only langid\n"
            "  biembed-repair-corpus -i corpus.txt -s en -t hi --no-similarity\n\n"
            "  # DP alignment — auto-download FastText vectors to $BASE_DIR/models/fasttext/\n"
            "  biembed-repair-corpus -d ./corpora/ -s bho -t hin --alignment-method dp "
            "--download-embeddings\n\n"
            "  # DP alignment with pre-downloaded FastText vectors (conventional path)\n"
            "  biembed-repair-corpus -d ./corpora/ -s bho -t hin --alignment-method dp \\\n"
            "    --src-emb $BASE_DIR/models/fasttext/cc.bho.300.bin \\\n"
            "    --tgt-emb $BASE_DIR/models/fasttext/cc.hi.300.bin\n\n"
            "  # Use corpora from NLPLowResLangDataCollection\n"
            "  biembed-repair-corpus -d $BHAASHIK_LOWRES_DATA_ROOT/corpora/bho-hin/ -s bho -t hin\n"
        ),
    )

    # -- Input (mutually exclusive) -----------------------------------------
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "-i", "--input", nargs="+", metavar="FILE",
        help="One or more input corpus files",
    )
    input_group.add_argument(
        "-d", "--directory", metavar="DIR",
        help="Input directory containing corpus files",
    )

    # -- Required ------------------------------------------------------------
    parser.add_argument(
        "-s", "--source-lang", required=True,
        help="Source language code (e.g. en, hi, mai, bho)",
    )
    parser.add_argument(
        "-t", "--target-lang", required=True,
        help="Target language code (e.g. hi, en, bho, hin)",
    )

    # -- Output --------------------------------------------------------------
    parser.add_argument(
        "-o", "--output-dir", default="./repaired",
        help="Output directory (default: ./repaired)",
    )
    parser.add_argument(
        "--output-format", choices=["standard", "tsv"], default="standard",
        help="Output format: separate files or combined TSV (default: standard)",
    )
    parser.add_argument(
        "--save-stats", metavar="PATH",
        help="Path to save repair statistics as JSON",
    )
    parser.add_argument(
        "--merge", action="store_true",
        help=(
            "Merge all file pairs into single output files "
            "(one source file + one target file per run)"
        ),
    )
    parser.add_argument(
        "--missing-marker", metavar="TEXT",
        default=DEFAULT_MISSING_MARKER,
        help=(
            "Boundary marker for missing translations "
            f"(default: {DEFAULT_MISSING_MARKER})"
        ),
    )

    # -- Language identification (ON by default) -----------------------------
    langid_group = parser.add_argument_group("language identification (on by default)")
    langid_group.add_argument(
        "--langid-backend",
        choices=["glotlid", "langid", "fasttext", "lingua"],
        default="langid",
        help="Language identification backend (default: langid)",
    )
    langid_group.add_argument(
        "--no-langid", action="store_true",
        help="Disable language identification entirely",
    )
    langid_group.add_argument(
        "--min-confidence", type=float, default=0.7,
        help="Minimum langid confidence threshold (default: 0.7)",
    )

    # -- Similarity model (ON by default) ------------------------------------
    sim_group = parser.add_argument_group("similarity matching (on by default)")
    sim_group.add_argument(
        "-m", "--model",
        choices=["labse", "laser", "sentence-transformers"],
        default="labse",
        help="Similarity model (default: labse)",
    )
    sim_group.add_argument(
        "--similarity-threshold", type=float, default=0.5,
        help="Similarity threshold for pair matching (default: 0.5)",
    )
    sim_group.add_argument(
        "--device", choices=["cpu", "cuda"], default="cpu",
        help="Device for similarity model (default: cpu)",
    )
    sim_group.add_argument(
        "--no-similarity", action="store_true",
        help="Disable similarity-based matching",
    )

    # -- Orientation ---------------------------------------------------------
    orient_group = parser.add_argument_group("orientation detection")
    orient_group.add_argument(
        "--no-detect-orientation", action="store_true",
        help="Skip orientation detection entirely",
    )
    orient_group.add_argument(
        "--no-fix-orientation", action="store_true",
        help="Detect orientation but don't fix it",
    )
    orient_group.add_argument(
        "--no-fix-per-line", action="store_true",
        help="Skip per-line orientation fixing",
    )

    # -- Noise filtering -----------------------------------------------------
    noise_group = parser.add_argument_group("noise filtering")
    noise_group.add_argument(
        "--no-remove-noise", action="store_true",
        help="Skip noise removal",
    )
    noise_group.add_argument(
        "--min-length", type=int, default=3,
        help="Minimum sentence length in characters (default: 3)",
    )
    noise_group.add_argument(
        "--max-length", type=int, default=1000,
        help="Maximum sentence length in characters (default: 1000)",
    )
    noise_group.add_argument(
        "--max-length-ratio", type=float, default=3.0,
        help="Maximum source/target length ratio (default: 3.0)",
    )
    noise_group.add_argument(
        "--keep-duplicates", action="store_true",
        help="Don't remove duplicate pairs",
    )

    # -- Alignment method ------------------------------------------------------
    align_group = parser.add_argument_group("alignment method")
    align_group.add_argument(
        "--alignment-method",
        choices=["line", "dp"],
        default="dp",
        help=(
            "Alignment strategy: 'line' (legacy line-by-line) or "
            "'dp' (dynamic programming with 1:N / N:1 support, default)"
        ),
    )
    align_group.add_argument(
        "--gap-penalty", type=float, default=0.3,
        help="DP gap penalty for skipping a sentence (default: 0.3)",
    )
    align_group.add_argument(
        "--merge-penalty", type=float, default=0.1,
        help="DP extra cost for 2:1 merge alignments (default: 0.1)",
    )
    align_group.add_argument(
        "--split-penalty", type=float, default=0.1,
        help="DP extra cost for 1:2 split alignments (default: 0.1)",
    )
    align_group.add_argument(
        "--no-sentence-splitting", action="store_true",
        help="Don't split multi-sentence lines before DP alignment",
    )

    # -- Bilingual embeddings -------------------------------------------------
    biemb_group = parser.add_argument_group("bilingual embeddings")
    biemb_group.add_argument(
        "--src-emb", metavar="PATH",
        help="Path to source-language FastText vectors (.bin). "
             "Conventional location: $BASE_DIR/models/fasttext/cc.{src}.300.bin",
    )
    biemb_group.add_argument(
        "--tgt-emb", metavar="PATH",
        help="Path to target-language FastText vectors (.bin). "
             "Conventional location: $BASE_DIR/models/fasttext/cc.{tgt}.300.bin",
    )
    biemb_group.add_argument(
        "--mapping-path", metavar="PATH",
        help="Path to save/load trained bilingual Procrustes mapping (.npz). "
             "Conventional location: models/bilingual/{pair}/procrustes.{pair}.npz",
    )
    biemb_group.add_argument(
        "--download-embeddings", action="store_true",
        help="Auto-download FastText Common Crawl vectors from fasttext.cc; "
             "stored under $BASE_DIR/models/fasttext/ (BASE_DIR defaults to ~/nlp_resources). "
             "Run 'python setup_project.py --models' to pre-download the LID model.",
    )

    # -- Sentence repair -----------------------------------------------------
    repair_group = parser.add_argument_group("sentence repair")
    repair_group.add_argument(
        "--no-fix-splits", action="store_true",
        help="Don't fix split sentences",
    )
    repair_group.add_argument(
        "--no-fix-joins", action="store_true",
        help="Don't fix joined sentences",
    )
    repair_group.add_argument(
        "--no-realign", action="store_true",
        help="Skip similarity-based realignment",
    )
    repair_group.add_argument(
        "--realignment-window", type=int, default=5,
        help="Realignment search window size (default: 5)",
    )

    # -- Directory options ---------------------------------------------------
    dir_group = parser.add_argument_group("directory options")
    dir_group.add_argument(
        "--no-recurse", action="store_true",
        help="Don't recurse into subdirectories",
    )
    dir_group.add_argument(
        "--file-pattern", default="*.txt",
        help="Glob pattern for matching corpus files (default: *.txt)",
    )

    # -- General -------------------------------------------------------------
    gen_group = parser.add_argument_group("general")
    gen_group.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: INFO)",
    )
    gen_group.add_argument(
        "--log-file", metavar="PATH",
        help="Path to log file",
    )
    gen_group.add_argument(
        "-v", "--verbose", action="store_true",
        help="Shorthand for --log-level DEBUG",
    )
    gen_group.add_argument(
        "-y", "--yes", action="store_true",
        help="Skip all confirmation prompts",
    )
    gen_group.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be done without executing",
    )

    return parser


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------


def _build_config(args: argparse.Namespace) -> RepairConfig:
    """Translate parsed CLI args into a :class:`RepairConfig`."""
    config = RepairConfig()

    config.set("source_lang", args.source_lang)
    config.set("target_lang", args.target_lang)
    config.set("output_format", args.output_format)
    config.set("min_confidence", args.min_confidence)

    # Similarity
    config.set("use_similarity_matching", not args.no_similarity)
    config.set("similarity_model", args.model)
    config.set("similarity_threshold", args.similarity_threshold)
    config.set("similarity_model_device", args.device)

    # Orientation
    config.set("detect_orientation", not args.no_detect_orientation)
    config.set("fix_orientation", not args.no_fix_orientation)
    config.set("fix_per_line_orientation", not args.no_fix_per_line)

    # Noise
    config.set("remove_noise", not args.no_remove_noise)
    config.set("min_length", args.min_length)
    config.set("max_length", args.max_length)
    config.set("max_length_ratio", args.max_length_ratio)
    config.set("remove_duplicates", not args.keep_duplicates)

    # Sentence repair
    config.set("fix_splits", not args.no_fix_splits)
    config.set("fix_joins", not args.no_fix_joins)
    config.set("realign_pairs", not args.no_realign)
    config.set("realignment_window", args.realignment_window)

    # DP alignment
    config.set("alignment_method", args.alignment_method)
    config.set("gap_penalty", args.gap_penalty)
    config.set("merge_penalty", args.merge_penalty)
    config.set("split_penalty", args.split_penalty)
    config.set("sentence_splitting", not args.no_sentence_splitting)

    # Bilingual embeddings
    config.set("bilingual_emb_src", args.src_emb)
    config.set("bilingual_emb_tgt", args.tgt_emb)
    config.set("bilingual_mapping_path", args.mapping_path)
    config.set("download_embeddings", args.download_embeddings)

    return config


def _setup_lang_identifier(args: argparse.Namespace):
    """Create a :class:`LanguageIdentifier` if langid is enabled.

    Returns the identifier instance (callable) or *None*.
    """
    if args.no_langid:
        return None

    try:
        from bilingual_embeddings.langid.identifier import LanguageIdentifier
    except ImportError:
        logger.warning(
            "langid dependencies not installed. "
            "Install with: pip install -e '.[langid]'  "
            "Or disable with --no-langid."
        )
        return None

    identifier = LanguageIdentifier(
        backend=args.langid_backend,
        threshold=args.min_confidence,
    )
    logger.info(
        "Language identification enabled (backend=%s, min_confidence=%.2f)",
        args.langid_backend,
        args.min_confidence,
    )
    return identifier


# ---------------------------------------------------------------------------
# Interactive confirmation
# ---------------------------------------------------------------------------


def _confirm(message: str, yes: bool = False) -> bool:
    """Prompt user for confirmation. Returns *True* if confirmed."""
    if yes:
        return True
    try:
        answer = input(f"{message} [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in ("y", "yes")


# ---------------------------------------------------------------------------
# Directory discovery
# ---------------------------------------------------------------------------

# Patterns that embed a language code in the filename
_LANG_PATTERNS = [
    # name.lang.ext  e.g. corpus.en.txt
    re.compile(r"^(?P<base>.+)\.(?P<lang>[a-z]{2,3})\.(?P<ext>[^.]+)$"),
    # name_lang.ext  e.g. 10_bho.txt  or  100_bh.txt
    re.compile(r"^(?P<base>.+)_(?P<lang>[a-z]{2,3})\.(?P<ext>[^.]+)$"),
    # name-lang.ext  e.g. corpus-en.txt
    re.compile(r"^(?P<base>.+)-(?P<lang>[a-z]{2,3})\.(?P<ext>[^.]+)$"),
]


def _extract_lang_from_filename(filename: str) -> Optional[Tuple[str, str, str]]:
    """Try to extract (base, lang_code, ext) from *filename*."""
    for pattern in _LANG_PATTERNS:
        m = pattern.match(filename)
        if m:
            return m.group("base"), m.group("lang"), m.group("ext")
    return None


def _lang_matches(file_lang: str, target_lang: str) -> bool:
    """Check if *file_lang* is an alias for *target_lang*."""
    target_aliases = _all_codes_for(target_lang)
    return file_lang.lower() in target_aliases


def _discover_corpus_files(
    directory: str,
    source_lang: str,
    target_lang: str,
    pattern: str = "*.txt",
    recursive: bool = True,
) -> Tuple[List[Dict[str, str]], List[str]]:
    """Discover and pair corpus files inside *directory*.

    Handles cross-directory pairing (e.g. ``Bhojpuri_Files/10_bho.txt``
    paired with ``Hindi_Files/10_hin.txt``) by matching on the numeric /
    base portion of the filename.

    Returns:
        A tuple of (paired_entries, unpaired_files).
        Each paired entry is a dict with keys ``mode``, ``source_file``,
        ``target_file``.  Unpaired files are paths with no counterpart.
    """
    if recursive:
        search = os.path.join(directory, "**", pattern)
        files = globmod.glob(search, recursive=True)
    else:
        search = os.path.join(directory, pattern)
        files = globmod.glob(search)

    # Exclude .wx. files (WX transliteration variants)
    files = [f for f in files if ".wx." not in os.path.basename(f)]
    files = sorted(files)

    if not files:
        logger.warning("No files matching '%s' found in %s", pattern, directory)
        return [], []

    # Classify every file by its language code
    source_files: Dict[str, str] = {}   # base_id → path
    target_files: Dict[str, str] = {}   # base_id → path
    unclassified: List[str] = []

    for fpath in files:
        fname = os.path.basename(fpath)
        parsed = _extract_lang_from_filename(fname)
        if parsed is None:
            unclassified.append(fpath)
            continue

        base, lang, ext = parsed
        if _lang_matches(lang, source_lang):
            source_files[base] = fpath
        elif _lang_matches(lang, target_lang):
            target_files[base] = fpath
        else:
            unclassified.append(fpath)

    # Pair by matching base IDs across source and target
    all_bases = set(source_files.keys()) | set(target_files.keys())
    results: List[Dict[str, str]] = []
    unpaired: List[str] = []

    for base in sorted(all_bases, key=_sort_key_for_base):
        src = source_files.get(base)
        tgt = target_files.get(base)
        if src and tgt:
            results.append({
                "mode": "paired",
                "base": base,
                "source_file": src,
                "target_file": tgt,
            })
        elif src:
            unpaired.append(src)
        else:
            unpaired.append(tgt)

    # Unclassified files go to unpaired
    unpaired.extend(unclassified)

    return results, unpaired


def _sort_key_for_base(base: str):
    """Sort bases numerically when they are purely numeric IDs."""
    try:
        return (0, int(base))
    except ValueError:
        return (1, base)


# ---------------------------------------------------------------------------
# Processing helpers
# ---------------------------------------------------------------------------


def _ensure_output_dir(output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)


def _read_lines(path: str) -> List[str]:
    """Read non-empty stripped lines from a file."""
    with open(path, "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip()]


def _repair_pairs(
    pairs: List[Tuple[str, str]],
    config: RepairConfig,
    lang_identifier,
    label: str = "",
) -> Tuple[List[Tuple[str, str]], Dict]:
    """Run the repair pipeline on *pairs* and return (repaired, stats)."""
    pipeline = CorpusRepairPipeline(
        config=config,
        lang_identifier=lang_identifier.identify if lang_identifier else None,
    )
    repaired = pipeline.repair(pairs)
    if label:
        logger.info(
            "[%s] %d pairs -> %d repaired",
            label, len(pairs), len(repaired),
        )
    return repaired, pipeline.stats


def _process_single_file(
    file_path: str,
    args: argparse.Namespace,
    config: RepairConfig,
    lang_identifier,
) -> Optional[List[Tuple[str, str]]]:
    """Repair one combined (delimiter-separated) corpus file.

    Returns repaired pairs if ``--merge`` is active, else writes output
    directly and returns *None*.
    """
    logger.info("Processing file: %s", file_path)

    if args.dry_run:
        logger.info("[dry-run] Would repair %s -> %s", file_path, args.output_dir)
        return [] if args.merge else None

    pipeline = CorpusRepairPipeline(
        config=config,
        lang_identifier=lang_identifier.identify if lang_identifier else None,
    )

    basename = os.path.splitext(os.path.basename(file_path))[0]

    if args.merge:
        pairs = pipeline.load_pairs(file_path)
        repaired = pipeline.repair(pairs)
        _log_stats(pipeline)
        return repaired

    _ensure_output_dir(args.output_dir)
    out_src = os.path.join(args.output_dir, f"{basename}.{args.source_lang}.txt")
    out_tgt = os.path.join(args.output_dir, f"{basename}.{args.target_lang}.txt")

    if args.output_format == "tsv":
        out_tsv = os.path.join(args.output_dir, f"{basename}.repaired.tsv")
        pairs = pipeline.load_pairs(file_path)
        repaired = pipeline.repair(pairs)
        with open(out_tsv, "w", encoding="utf-8") as fh:
            for src, tgt in repaired:
                fh.write(f"{src}\t{tgt}\n")
        logger.info("Wrote %d pairs to %s", len(repaired), out_tsv)
    else:
        pipeline.repair_file(file_path, out_src, out_tgt)
        logger.info("Wrote repaired files: %s, %s", out_src, out_tgt)

    if args.save_stats:
        pipeline.save_stats(args.save_stats)

    _log_stats(pipeline)
    return None


def _process_paired_files(
    source_file: str,
    target_file: str,
    args: argparse.Namespace,
    config: RepairConfig,
    lang_identifier,
    label: str = "",
) -> Optional[List[Tuple[str, str]]]:
    """Repair a pre-paired source/target file pair.

    Language identification and orientation heuristics are *always*
    applied — filename pairing is just a structural hint, not a
    guarantee of correct direction.

    Returns repaired pairs if ``--merge`` is active, else writes per-file
    output and returns *None*.
    """
    logger.info("Processing paired files: %s + %s", source_file, target_file)

    if args.dry_run:
        logger.info(
            "[dry-run] Would repair %s + %s -> %s",
            source_file, target_file, args.output_dir,
        )
        return [] if args.merge else None

    source_lines = _read_lines(source_file)
    target_lines = _read_lines(target_file)

    min_len = min(len(source_lines), len(target_lines))
    if len(source_lines) != len(target_lines):
        logger.warning(
            "Line count mismatch: %s has %d lines, %s has %d lines. "
            "Using first %d pairs.",
            source_file, len(source_lines),
            target_file, len(target_lines),
            min_len,
        )
    pairs = list(zip(source_lines[:min_len], target_lines[:min_len]))

    tag = label or os.path.basename(source_file)
    repaired, stats = _repair_pairs(pairs, config, lang_identifier, label=tag)

    if args.merge:
        return repaired

    # Write per-file output
    _ensure_output_dir(args.output_dir)
    basename = _extract_lang_from_filename(os.path.basename(source_file))
    if basename:
        base = basename[0]
    else:
        base = os.path.splitext(os.path.basename(source_file))[0]

    if args.output_format == "tsv":
        out_tsv = os.path.join(args.output_dir, f"{base}.repaired.tsv")
        with open(out_tsv, "w", encoding="utf-8") as fh:
            for src, tgt in repaired:
                fh.write(f"{src}\t{tgt}\n")
        logger.info("Wrote %d pairs to %s", len(repaired), out_tsv)
    else:
        out_src = os.path.join(args.output_dir, f"{base}.{args.source_lang}.txt")
        out_tgt = os.path.join(args.output_dir, f"{base}.{args.target_lang}.txt")
        pipeline_tmp = CorpusRepairPipeline(config=config)
        pipeline_tmp.save_standard_format(repaired, out_src, out_tgt)

    if args.save_stats:
        import json as _json
        with open(args.save_stats, "w") as fh:
            _json.dump(stats, fh, indent=2)

    return None


def _process_directory(
    args: argparse.Namespace,
    config: RepairConfig,
    lang_identifier,
) -> None:
    """Discover and repair all corpus files in a directory."""
    directory = args.directory
    recursive = not args.no_recurse

    logger.info(
        "Scanning directory: %s (recursive=%s, pattern=%s)",
        directory, recursive, args.file_pattern,
    )

    entries, unpaired = _discover_corpus_files(
        directory,
        args.source_lang,
        args.target_lang,
        pattern=args.file_pattern,
        recursive=recursive,
    )

    if not entries and not unpaired:
        logger.error("No corpus files found in %s", directory)
        sys.exit(1)

    # Display discovered files
    print(f"\nDiscovered {len(entries)} paired item(s):\n")
    for i, entry in enumerate(entries, 1):
        print(f"  {i}. [{entry['base']}]")
        print(f"     src: {entry['source_file']}")
        print(f"     tgt: {entry['target_file']}")

    if unpaired:
        print(f"\n  {len(unpaired)} unpaired file(s):")
        for f in unpaired:
            print(f"    - {f}")

    if args.merge:
        print(f"\n  Output mode: MERGE all into single files in {args.output_dir}")
    print()

    if not _confirm("Proceed with repair?", yes=args.yes):
        logger.info("Aborted by user.")
        return

    if args.dry_run:
        logger.info("[dry-run] Would process %d paired + %d unpaired item(s).",
                     len(entries), len(unpaired))
        return

    merged_pairs: List[Tuple[str, str]] = []
    all_stats: Dict[str, Dict] = {}

    for entry in entries:
        result = _process_paired_files(
            entry["source_file"],
            entry["target_file"],
            args, config, lang_identifier,
            label=entry["base"],
        )
        if args.merge and result is not None:
            merged_pairs.extend(result)

    # Handle unpaired files: include content with missing markers
    if unpaired:
        marker = args.missing_marker
        for fpath in unpaired:
            logger.info("Unpaired file (no counterpart): %s", fpath)
            lines = _read_lines(fpath)
            fname = os.path.basename(fpath)
            parsed = _extract_lang_from_filename(fname)
            if parsed:
                _, file_lang, _ = parsed
                is_source = _lang_matches(file_lang, args.source_lang)
            else:
                # Cannot determine language from filename – try langid
                is_source = True  # fallback
                if lang_identifier and lines:
                    detected_lang, conf = lang_identifier.identify(lines[0])
                    if _lang_matches(detected_lang, args.target_lang):
                        is_source = False

            boundary = f"{marker} [from: {fpath}]"
            if args.merge:
                for line in lines:
                    if is_source:
                        merged_pairs.append((line, boundary))
                    else:
                        merged_pairs.append((boundary, line))
                logger.info(
                    "Added %d lines from unpaired file with missing marker",
                    len(lines),
                )
            else:
                _ensure_output_dir(args.output_dir)
                base = parsed[0] if parsed else os.path.splitext(fname)[0]
                out_src = os.path.join(
                    args.output_dir, f"{base}.{args.source_lang}.txt"
                )
                out_tgt = os.path.join(
                    args.output_dir, f"{base}.{args.target_lang}.txt"
                )
                with open(out_src, "w", encoding="utf-8") as sf, \
                     open(out_tgt, "w", encoding="utf-8") as tf:
                    for line in lines:
                        if is_source:
                            sf.write(line + "\n")
                            tf.write(boundary + "\n")
                        else:
                            sf.write(boundary + "\n")
                            tf.write(line + "\n")
                logger.info("Wrote unpaired file with markers: %s, %s",
                            out_src, out_tgt)

    # Write merged output
    if args.merge:
        _write_merged_output(merged_pairs, args)


def _write_merged_output(
    pairs: List[Tuple[str, str]],
    args: argparse.Namespace,
) -> None:
    """Write all accumulated pairs into single output files."""
    _ensure_output_dir(args.output_dir)
    if args.output_format == "tsv":
        out_path = os.path.join(
            args.output_dir,
            f"{args.source_lang}-{args.target_lang}.repaired.tsv",
        )
        with open(out_path, "w", encoding="utf-8") as fh:
            for src, tgt in pairs:
                fh.write(f"{src}\t{tgt}\n")
        logger.info("Wrote %d merged pairs to %s", len(pairs), out_path)
    else:
        out_src = os.path.join(
            args.output_dir,
            f"{args.source_lang}-{args.target_lang}.{args.source_lang}.txt",
        )
        out_tgt = os.path.join(
            args.output_dir,
            f"{args.source_lang}-{args.target_lang}.{args.target_lang}.txt",
        )
        with open(out_src, "w", encoding="utf-8") as sf, \
             open(out_tgt, "w", encoding="utf-8") as tf:
            for src, tgt in pairs:
                sf.write(src + "\n")
                tf.write(tgt + "\n")
        logger.info(
            "Wrote %d merged pairs:\n  %s\n  %s",
            len(pairs), out_src, out_tgt,
        )


def _log_stats(pipeline: CorpusRepairPipeline) -> None:
    """Log a short summary of repair statistics."""
    stats = pipeline.stats
    if not stats:
        return
    logger.info("Repair statistics:")
    for key, value in stats.items():
        logger.info("  %s: %s", key, value)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def repair_corpus_command() -> None:
    """Entry point for the ``biembed-repair-corpus`` CLI command."""
    parser = _build_parser()
    args = parser.parse_args()

    # Resolve log level
    log_level = "DEBUG" if args.verbose else args.log_level

    setup_logger(
        name="bilingual_embeddings",
        level=log_level,
        log_file=args.log_file,
    )

    logger.debug("Parsed arguments: %s", args)

    # Build config and optional langid
    config = _build_config(args)
    lang_identifier = _setup_lang_identifier(args)

    if args.directory:
        _process_directory(args, config, lang_identifier)
    else:
        # One or more individual files
        merged_pairs: List[Tuple[str, str]] = []
        for file_path in args.input:
            if not os.path.isfile(file_path):
                logger.error("File not found: %s", file_path)
                sys.exit(1)
            result = _process_single_file(file_path, args, config, lang_identifier)
            if args.merge and result is not None:
                merged_pairs.extend(result)

        if args.merge and merged_pairs:
            _write_merged_output(merged_pairs, args)

    logger.info("Done.")
