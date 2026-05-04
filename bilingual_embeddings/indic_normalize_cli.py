"""CLI for ISO 639-3-aware Indic corpus normalization."""

from __future__ import annotations

import argparse
import json
import sys

from bilingual_embeddings.indic.normalization import IndicNormalizationConfig, normalize_file


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bilingual_embeddings.indic_normalize_cli",
        description="Normalize Indic corpus text using ISO 639-3 language profiles.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python -m bilingual_embeddings.indic_normalize_cli --language bho --input bho.raw.txt --output bho.norm.txt
  python -m bilingual_embeddings.indic_normalize_cli --language hin --input hi.txt --output hin.norm.txt --keep-empty
  python -m bilingual_embeddings.cli indic-normalize --language mai --input mai.raw.txt --output mai.norm.txt
  biembed-indic-normalize --language bho --input bho.raw.txt --output bho.norm.txt

Language identifiers are canonicalized to ISO 639-3. For example, --language hi
is accepted as an input alias but recorded as hin internally.
""",
    )
    parser.add_argument("--language", required=True, help="Language code or alias, canonicalized to ISO 639-3.")
    parser.add_argument("--input", required=True, help="Input UTF-8 text file.")
    parser.add_argument("--output", required=True, help="Output UTF-8 text file.")
    parser.add_argument(
        "--unicode-form",
        choices=["NFC", "NFKC", "NFD", "NFKD"],
        default="NFC",
        help="Unicode normalization form. (default: NFC)",
    )
    parser.add_argument(
        "--keep-empty",
        action="store_true",
        help="Keep lines that normalize to an empty string.",
    )
    parser.add_argument(
        "--preserve-zero-width",
        action="store_true",
        help="Preserve zero-width characters instead of stripping them.",
    )
    parser.add_argument(
        "--preserve-controls",
        action="store_true",
        help="Preserve Unicode control characters instead of stripping them.",
    )
    parser.add_argument(
        "--no-punctuation-normalization",
        action="store_true",
        help="Disable punctuation and punctuation-spacing normalization.",
    )
    parser.add_argument(
        "--no-digit-normalization",
        action="store_true",
        help="Keep Devanagari digits instead of converting them to ASCII digits.",
    )
    parser.add_argument(
        "--stats-output",
        help="Optional JSON file for normalization statistics. Defaults to stdout.",
    )
    return parser


def _write_stats(path: str | None, stats: dict) -> None:
    text = json.dumps(stats, indent=2, sort_keys=True) + "\n"
    if path:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
    else:
        print(text, end="")


def indic_normalize_command() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    try:
        config = IndicNormalizationConfig(
            language=args.language,
            unicode_form=args.unicode_form,
            strip_zero_width=not args.preserve_zero_width,
            strip_control_chars=not args.preserve_controls,
            normalize_punctuation=not args.no_punctuation_normalization,
            normalize_digits=not args.no_digit_normalization,
        )
        stats = normalize_file(
            args.input,
            args.output,
            config,
            keep_empty=args.keep_empty,
        )
        stats_dict = stats.as_dict()
        stats_dict["language"] = config.language
        _write_stats(args.stats_output, stats_dict)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    indic_normalize_command()
