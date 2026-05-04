"""CLI for tokenizer adaptation planning."""

from __future__ import annotations

import argparse
import json
import sys

from bilingual_embeddings.vocab.token_selection import (
    TokenSelectionConfig,
    select_tokens_from_files,
    write_token_candidates,
)
from bilingual_embeddings.vocab.embedding_transplant import (
    TransplantConfig,
    initialize_added_embeddings_from_files,
)
from bilingual_embeddings.vocab.tokenizer_extension import TokenizerExtensionPlan


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bilingual_embeddings.tokenizer_cli",
        description="Prepare tokenizer-extension candidates for low-resource Indic languages.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python -m bilingual_embeddings.tokenizer_cli select --language bho --corpus bho.norm.txt \\
      --lexicon bho-hin.lexicon.tsv --existing-vocab muril.vocab \\
      --output bho.added_tokens.jsonl --max-tokens 5000
  python -m bilingual_embeddings.tokenizer_cli select --language mai --corpus mai.norm.txt \\
      --output mai.added_tokens.jsonl --min-frequency 3
  python -m bilingual_embeddings.tokenizer_cli transplant --candidates bho.added_tokens.jsonl \\
      --existing-vectors muril.vec --output bho.init_embeddings.npz \\
      --metadata-output bho.init_embeddings.json
  biembed-tokenizer select --language bho --corpus bho.norm.txt --output bho.added_tokens.jsonl

This command only creates a deterministic added-token plan. Model-specific
embedding resizing/transplant is handled by the later checkpoint-adaptation step.
""",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select", help="Select added-token candidates from corpora and lexicons.")
    select.add_argument("--language", required=True, help="Language code or alias, canonicalized to ISO 639-3.")
    select.add_argument("--corpus", nargs="+", required=True, help="One or more normalized corpus files.")
    select.add_argument("--output", required=True, help="Output JSONL added-token plan.")
    select.add_argument("--lexicon", nargs="*", default=(), help="Optional canonical TSV lexicons.")
    select.add_argument("--existing-vocab", help="Optional existing vocab file to exclude.")
    select.add_argument("--min-frequency", type=int, default=2, help="Minimum corpus frequency. (default: 2)")
    select.add_argument("--min-length", type=int, default=2, help="Minimum token length. (default: 2)")
    select.add_argument("--max-length", type=int, default=40, help="Maximum token length. (default: 40)")
    select.add_argument("--max-tokens", type=int, default=5000, help="Maximum selected tokens. (default: 5000)")
    select.add_argument("--no-normalize", action="store_true", help="Disable normalization before token counting.")
    select.add_argument(
        "--include-lexicon-targets",
        action="store_true",
        help="Include lexicon target words when target language matches --language.",
    )

    transplant = sub.add_parser(
        "transplant",
        help="Initialize added-token embeddings from existing vectors and optional lexicons.",
    )
    transplant.add_argument("--candidates", required=True, help="JSONL added-token plan.")
    transplant.add_argument("--existing-vectors", required=True, help="Existing token vectors in text format.")
    transplant.add_argument("--output", required=True, help="Output .npz file with tokens and vectors.")
    transplant.add_argument("--metadata-output", help="Optional JSON metadata output.")
    transplant.add_argument("--lexicon", nargs="*", default=(), help="Optional canonical TSV lexicons.")
    transplant.add_argument(
        "--min-neighbor-similarity",
        type=float,
        default=0.72,
        help="Minimum string-neighbor similarity for transplant. (default: 0.72)",
    )
    transplant.add_argument("--random-seed", type=int, default=42, help="Random fallback seed.")
    transplant.add_argument(
        "--random-fallback",
        action="store_true",
        help="Use deterministic random fallback instead of average vector.",
    )
    return parser


def tokenizer_command() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    try:
        if args.command == "select":
            config = TokenSelectionConfig(
                language=args.language,
                min_frequency=args.min_frequency,
                min_length=args.min_length,
                max_length=args.max_length,
                max_tokens=args.max_tokens,
                normalize=not args.no_normalize,
                include_lexicon_targets=args.include_lexicon_targets,
            )
            candidates = select_tokens_from_files(
                args.corpus,
                config,
                existing_vocab_path=args.existing_vocab,
                lexicon_paths=args.lexicon,
            )
            write_token_candidates(candidates, args.output)
            plan = TokenizerExtensionPlan.from_candidates(candidates)
            print(
                json.dumps(
                    {
                        "language": plan.language,
                        "tokens": len(plan.tokens),
                        "output": args.output,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        elif args.command == "transplant":
            result = initialize_added_embeddings_from_files(
                args.candidates,
                args.existing_vectors,
                lexicon_paths=args.lexicon,
                config=TransplantConfig(
                    min_neighbor_similarity=args.min_neighbor_similarity,
                    random_seed=args.random_seed,
                    use_average_fallback=not args.random_fallback,
                ),
            )
            result.save(args.output, args.metadata_output)
            sources: dict[str, int] = {}
            for record in result.records:
                sources[record.source] = sources.get(record.source, 0) + 1
            print(
                json.dumps(
                    {
                        "tokens": len(result.tokens),
                        "dimension": int(result.vectors.shape[1]) if result.vectors.ndim == 2 else 0,
                        "sources": sources,
                        "output": args.output,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            parser.error(f"unknown command: {args.command}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    tokenizer_command()
