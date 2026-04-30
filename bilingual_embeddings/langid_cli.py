"""CLI entry point for language identification (``biembed-langid``).

Identifies the language of each line in an input file using one of several
backends and optionally filters or annotates the output.

Usage examples::

    # Identify language of every line using the default langid backend
    biembed-langid --input corpus.txt

    # Use FastText LID model (auto-resolves from $BASE_DIR/models/fasttext/lid.176.bin)
    biembed-langid --input corpus.txt --output annotated.tsv --backend fasttext

    # Use FastText with explicit model path
    biembed-langid --input corpus.txt --backend fasttext --model-path /path/to/lid.176.bin

    # Filter: keep only Hindi lines with confidence >= 0.8
    biembed-langid --input corpus.txt --filter-lang hi --threshold 0.8 --keep-only

    # Pipe from stdin, output JSON
    cat corpus.txt | biembed-langid --format json

    # Use Devanagari marker-based detection for closely related Indic languages
    biembed-langid --input corpus.txt --backend indic --src-lang mai --tgt-lang hin
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional


# ---------------------------------------------------------------------------
# Backend wrappers
# ---------------------------------------------------------------------------


def _make_langid_detector(model_path: Optional[str], threshold: float):
    """Return (detect_fn) using the langid library."""
    import langid as _langid

    _langid.set_languages(None)  # allow all languages

    def detect(text: str):
        lang, conf = _langid.classify(text)
        return lang, float(conf)

    return detect


def _make_fasttext_detector(model_path: Optional[str], threshold: float):
    """Return (detect_fn) using the fasttext LID model."""
    import os

    try:
        import fasttext
    except ImportError:
        raise ImportError("fasttext not installed: pip install fasttext-wheel")

    if not model_path:
        base_dir = os.path.expanduser(os.environ.get("BASE_DIR", "~/nlp_resources"))
        model_path = os.path.join(base_dir, "models", "fasttext", "lid.176.bin")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"FastText LID model not found at {model_path}.\n"
            "Run:  python setup_project.py --models\n"
            "Or set BASE_DIR to your shared nlp_resources root and re-run."
        )

    model = fasttext.load_model(model_path)

    def detect(text: str):
        labels, probs = model.predict(text.replace("\n", " "), k=1)
        lang = labels[0].replace("__label__", "")
        return lang, float(probs[0])

    return detect


def _make_lingua_detector(model_path: Optional[str], threshold: float):
    """Return (detect_fn) using the lingua-language-detector library."""
    try:
        from lingua import Language, LanguageDetectorBuilder
    except ImportError:
        raise ImportError(
            "lingua-language-detector not installed: "
            "pip install lingua-language-detector"
        )

    detector = LanguageDetectorBuilder.from_all_languages().build()

    def detect(text: str):
        result = detector.detect_language_of(text)
        if result is None:
            return "unknown", 0.0
        # lingua returns Language enum; convert to ISO 639-1
        lang = result.iso_code_639_1.name.lower()
        conf = detector.compute_language_confidence(text, result)
        return lang, float(conf)

    return detect


def _make_glotlid_detector(model_path: Optional[str], threshold: float):
    """Return (detect_fn) using GlotLID."""
    try:
        from bilingual_embeddings.langid.identifier import LanguageIdentifier
    except ImportError:
        raise ImportError("bilingual_embeddings.langid not available")

    identifier = LanguageIdentifier(
        backend="glotlid",
        model_path=model_path,
        threshold=threshold,
    )

    def detect(text: str):
        return identifier.identify(text)

    return detect


def _make_indic_detector(src_lang: Optional[str], tgt_lang: Optional[str]):
    """Return (detect_fn) using the rule-based IndicLangDetector for closely
    related Devanagari languages (mai/mag/bho/hin)."""
    from bilingual_embeddings.langid.indic_markers import make_binary_detector

    if not src_lang or not tgt_lang:
        raise ValueError(
            "--src-lang and --tgt-lang are required for --backend indic"
        )

    detector = make_binary_detector(src_lang, tgt_lang)

    def detect(text: str):
        lang, conf = detector.detect(text)
        return lang, float(conf)

    return detect


_BACKENDS = {
    "langid": _make_langid_detector,
    "fasttext": _make_fasttext_detector,
    "lingua": _make_lingua_detector,
    "glotlid": _make_glotlid_detector,
}


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------


def _format_tsv(line: str, lang: str, conf: float) -> str:
    return f"{line}\t{lang}\t{conf:.4f}"


def _format_json(line: str, lang: str, conf: float) -> str:
    return json.dumps({"text": line, "lang": lang, "confidence": conf}, ensure_ascii=False)


def _format_plain(line: str, lang: str, conf: float) -> str:
    return f"{lang}\t{conf:.4f}"


_FORMATTERS = {
    "tsv": _format_tsv,
    "json": _format_json,
    "plain": _format_plain,
}


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="biembed-langid",
        description="Identify the language of each line in a file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    io_grp = p.add_argument_group("Input / Output")
    io_grp.add_argument(
        "--input", "-i", metavar="FILE",
        help="Input file (default: stdin). One sentence per line.",
    )
    io_grp.add_argument(
        "--output", "-o", metavar="FILE",
        help="Output file (default: stdout).",
    )
    io_grp.add_argument(
        "--format", "-f", choices=["tsv", "json", "plain"], default="tsv",
        help="Output format: tsv=<text>\\t<lang>\\t<conf>, "
             "json={text,lang,confidence}, plain=<lang>\\t<conf>. (default: tsv)",
    )

    det_grp = p.add_argument_group("Detection")
    det_grp.add_argument(
        "--backend", "-b",
        choices=["langid", "fasttext", "lingua", "glotlid", "indic"],
        default="langid",
        help="Language identification backend. (default: langid)",
    )
    det_grp.add_argument(
        "--model-path", metavar="PATH",
        help="Path to backend model file. For fasttext, defaults to "
             "$BASE_DIR/models/fasttext/lid.176.bin (BASE_DIR defaults to "
             "~/nlp_resources). For glotlid, use a local GlotLID model path "
             "or let huggingface_hub cache cis-lmu/glotlid/model.bin.",
    )
    det_grp.add_argument(
        "--threshold", "-t", type=float, default=0.0, metavar="FLOAT",
        help="Minimum confidence threshold. Lines below this are labeled "
             "'unknown'. (default: 0.0 — disabled)",
    )
    det_grp.add_argument(
        "--src-lang", metavar="LANG",
        help="Source language code (required for --backend indic).",
    )
    det_grp.add_argument(
        "--tgt-lang", metavar="LANG",
        help="Target language code (required for --backend indic).",
    )

    filt_grp = p.add_argument_group("Filtering")
    filt_grp.add_argument(
        "--filter-lang", metavar="LANG", nargs="+",
        help="Language code(s) to highlight. When combined with --keep-only, "
             "only matching lines are written to the output.",
    )
    filt_grp.add_argument(
        "--keep-only", action="store_true",
        help="Output only lines whose detected language matches --filter-lang.",
    )

    p.add_argument("--verbose", "-v", action="store_true")
    return p


def langid_command() -> None:
    """Entry point for ``biembed-langid``."""
    parser = _build_parser()
    args = parser.parse_args()

    # Build detector
    if args.backend == "indic":
        detect_fn = _make_indic_detector(args.src_lang, args.tgt_lang)
    else:
        factory = _BACKENDS[args.backend]
        detect_fn = factory(args.model_path, args.threshold)

    formatter = _FORMATTERS[args.format]
    filter_langs: Optional[List[str]] = args.filter_lang

    # Open I/O
    in_fh = open(args.input, encoding="utf-8") if args.input else sys.stdin
    out_fh = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout

    n_total = 0
    n_written = 0
    n_below_threshold = 0
    lang_counts: dict = {}

    try:
        for raw_line in in_fh:
            line = raw_line.rstrip("\n")
            if not line.strip():
                if not args.keep_only:
                    print("", file=out_fh)
                continue

            n_total += 1
            lang, conf = detect_fn(line)

            if args.threshold > 0 and conf < args.threshold:
                lang = "unknown"
                n_below_threshold += 1

            lang_counts[lang] = lang_counts.get(lang, 0) + 1

            # Filtering
            if filter_langs and args.keep_only and lang not in filter_langs:
                continue

            print(formatter(line, lang, conf), file=out_fh)
            n_written += 1

    finally:
        if args.input:
            in_fh.close()
        if args.output:
            out_fh.close()

    if args.verbose:
        print(f"\n--- Language ID summary ---", file=sys.stderr)
        print(f"Total lines:      {n_total}", file=sys.stderr)
        print(f"Written:          {n_written}", file=sys.stderr)
        if args.threshold > 0:
            print(f"Below threshold:  {n_below_threshold}", file=sys.stderr)
        print(f"Language counts:", file=sys.stderr)
        for lang, cnt in sorted(lang_counts.items(), key=lambda x: -x[1]):
            print(f"  {lang:10s}  {cnt:6d}", file=sys.stderr)


if __name__ == "__main__":
    langid_command()
