"""CLI for language-ID-based corpus cleaning (``biembed-clean-corpus``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bilingual_embeddings.langid.cleaners import CorpusCleaner, ParallelCorpusCleaner
from bilingual_embeddings.langid.identifier import LanguageIdentifier


def _build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="biembed-clean-corpus",
        description="Clean monolingual or parallel corpora using language identification.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  biembed-clean-corpus mono --input hi.txt --output hi.clean.txt --language hi
  biembed-clean-corpus mono --input mai.txt --output mai.clean.txt --language mai --backend langid
  biembed-clean-corpus parallel --source-input mai.txt --target-input hi.txt \\
      --source-output mai.clean.txt --target-output hi.clean.txt \\
      --source-lang mai --target-lang hi --backend langid

The default backend is langid because it works without model downloads. Use
--backend glotlid only when GlotLID code/model access is configured locally.
""",
    )


def _add_common(group: argparse.ArgumentParser) -> None:
    group.add_argument(
        "--backend",
        choices=["glotlid", "langid", "fasttext", "lingua"],
        default="langid",
        help="Language identification backend. (default: langid)",
    )
    group.add_argument("--model-path", help="Optional backend model path.")
    group.add_argument(
        "--min-confidence",
        type=float,
        default=0.7,
        help="Minimum language-ID confidence. (default: 0.7)",
    )
    group.add_argument("--min-length", type=int, default=5, help="Minimum line length.")
    group.add_argument("--max-length", type=int, default=1000, help="Maximum line length.")
    group.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep duplicate lines/pairs instead of removing them.",
    )
    group.add_argument(
        "--stats-output",
        help="Optional JSON path for cleaning statistics.",
    )


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="mode", required=True)

    mono = sub.add_parser(
        "mono",
        help="Clean a monolingual corpus.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mono.add_argument("--input", required=True, help="Input text file.")
    mono.add_argument("--output", required=True, help="Cleaned output text file.")
    mono.add_argument("--language", required=True, help="Expected language code.")
    _add_common(mono)

    parallel = sub.add_parser(
        "parallel",
        help="Clean aligned source/target files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parallel.add_argument("--source-input", required=True, help="Source input text file.")
    parallel.add_argument("--target-input", required=True, help="Target input text file.")
    parallel.add_argument("--source-output", required=True, help="Cleaned source output file.")
    parallel.add_argument("--target-output", required=True, help="Cleaned target output file.")
    parallel.add_argument("--source-lang", required=True, help="Expected source language code.")
    parallel.add_argument("--target-lang", required=True, help="Expected target language code.")
    parallel.add_argument(
        "--max-length-ratio",
        type=float,
        default=3.0,
        help="Maximum source/target character length ratio. (default: 3.0)",
    )
    _add_common(parallel)


def _make_identifier(args: argparse.Namespace) -> LanguageIdentifier:
    return LanguageIdentifier(
        backend=args.backend,
        model_path=args.model_path,
        threshold=args.min_confidence,
    )


def _write_stats(path: str | None, stats: dict) -> None:
    if not path:
        print(json.dumps(stats, indent=2, sort_keys=True))
        return
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def clean_corpus_command() -> None:
    parser = _build_parser()
    _add_arguments(parser)
    args = parser.parse_args()

    try:
        identifier = _make_identifier(args)
        common = {
            "identifier": identifier,
            "min_confidence": args.min_confidence,
            "min_length": args.min_length,
            "max_length": args.max_length,
            "remove_duplicates": not args.keep_duplicates,
        }

        if args.mode == "mono":
            cleaner = CorpusCleaner(args.language, **common)
            cleaner.clean_file(args.input, args.output)
        else:
            cleaner = ParallelCorpusCleaner(
                args.source_lang,
                args.target_lang,
                max_length_ratio=args.max_length_ratio,
                **common,
            )
            cleaner.clean_file(
                args.source_input,
                args.target_input,
                args.source_output,
                args.target_output,
            )

        _write_stats(args.stats_output, cleaner.get_stats())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    clean_corpus_command()
