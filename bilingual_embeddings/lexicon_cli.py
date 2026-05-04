"""CLI for seed lexicon extraction, merging, scoring, filtering, and stats."""

from __future__ import annotations

import argparse
import json
import sys

from bilingual_embeddings.lexicon.extract import ExtractionConfig, extract_from_parallel_files
from bilingual_embeddings.lexicon.io import read_lexicon, write_lexicon
from bilingual_embeddings.lexicon.merge import filter_lexicon, merge_lexicons
from bilingual_embeddings.lexicon.score import score_lexicon_entries
from bilingual_embeddings.lexicon.stats import lexicon_stats


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bilingual_embeddings.lexicon_cli",
        description="Build and manage ISO 639-3 seed lexicons for low-resource alignment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python -m bilingual_embeddings.lexicon_cli extract --source bho.txt --target hin.txt \\
      --source-lang bho --target-lang hin --output bho-hin.lexicon.tsv
  python -m bilingual_embeddings.lexicon_cli merge --input mined.tsv dictionary.tsv --output merged.tsv
  python -m bilingual_embeddings.lexicon_cli score --input merged.tsv --output scored.tsv --edit-weight 0.3
  python -m bilingual_embeddings.lexicon_cli filter --input merged.tsv --output strong.tsv --min-score 0.4
  python -m bilingual_embeddings.lexicon_cli stats --input bho-hin.lexicon.tsv
  biembed-lexicon score --input merged.tsv --output scored.tsv
""",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract", help="Extract lexicon candidates from parallel files.")
    extract.add_argument("--source", required=True, help="Source-side aligned text file.")
    extract.add_argument("--target", required=True, help="Target-side aligned text file.")
    extract.add_argument("--source-lang", required=True, help="Source language code or alias.")
    extract.add_argument("--target-lang", required=True, help="Target language code or alias.")
    extract.add_argument("--output", required=True, help="Output canonical TSV lexicon.")
    extract.add_argument("--min-count", type=int, default=1, help="Minimum pair count. (default: 1)")
    extract.add_argument("--min-score", type=float, default=0.0, help="Minimum pair score. (default: 0)")
    extract.add_argument("--max-pairs", type=int, help="Keep only top N entries.")
    extract.add_argument(
        "--max-sentence-tokens",
        type=int,
        default=80,
        help="Skip sentence pairs longer than this token count. (default: 80)",
    )
    extract.add_argument(
        "--source-name",
        default="parallel",
        help="Provenance label stored in the lexicon. (default: parallel)",
    )
    extract.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable Indic normalization before token extraction.",
    )

    merge = sub.add_parser("merge", help="Merge canonical TSV lexicons.")
    merge.add_argument("--input", nargs="+", required=True, help="Input TSV lexicon files.")
    merge.add_argument("--output", required=True, help="Merged output TSV lexicon.")

    filt = sub.add_parser("filter", help="Filter a canonical TSV lexicon.")
    filt.add_argument("--input", required=True, help="Input TSV lexicon.")
    filt.add_argument("--output", required=True, help="Filtered output TSV lexicon.")
    filt.add_argument("--min-score", type=float, default=0.0, help="Minimum pair score. (default: 0)")
    filt.add_argument("--max-pairs", type=int, help="Keep only top N entries.")

    score = sub.add_parser("score", help="Rescore a canonical TSV lexicon.")
    score.add_argument("--input", required=True, help="Input TSV lexicon.")
    score.add_argument("--output", required=True, help="Scored output TSV lexicon.")
    score.add_argument(
        "--frequency-weight",
        type=float,
        default=0.5,
        help="Weight for the existing score/frequency component. (default: 0.5)",
    )
    score.add_argument(
        "--edit-weight",
        type=float,
        default=0.5,
        help="Weight for character edit similarity. (default: 0.5)",
    )
    score.add_argument(
        "--source-name",
        default="scored",
        help="Provenance label stored in the lexicon. (default: scored)",
    )

    stats = sub.add_parser("stats", help="Print compact lexicon statistics as JSON.")
    stats.add_argument("--input", required=True, help="Input TSV lexicon.")
    return parser


def lexicon_command() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    try:
        if args.command == "extract":
            config = ExtractionConfig(
                src_lang=args.source_lang,
                tgt_lang=args.target_lang,
                min_count=args.min_count,
                min_score=args.min_score,
                max_sentence_tokens=args.max_sentence_tokens,
                max_pairs=args.max_pairs,
                source_name=args.source_name,
                normalize=not args.no_normalize,
            )
            entries = extract_from_parallel_files(args.source, args.target, config)
            write_lexicon(entries, args.output)
        elif args.command == "merge":
            entries = []
            for path in args.input:
                entries.extend(read_lexicon(path))
            write_lexicon(merge_lexicons(entries), args.output)
        elif args.command == "filter":
            entries = read_lexicon(args.input)
            write_lexicon(
                filter_lexicon(entries, min_score=args.min_score, max_pairs=args.max_pairs),
                args.output,
            )
        elif args.command == "score":
            entries = read_lexicon(args.input)
            write_lexicon(
                score_lexicon_entries(
                    entries,
                    frequency_weight=args.frequency_weight,
                    edit_weight=args.edit_weight,
                    source_name=args.source_name,
                ),
                args.output,
            )
        elif args.command == "stats":
            print(json.dumps(lexicon_stats(read_lexicon(args.input)), indent=2, sort_keys=True))
        else:
            parser.error(f"unknown command: {args.command}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    lexicon_command()
