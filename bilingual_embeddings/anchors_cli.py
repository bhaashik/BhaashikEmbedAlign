"""CLI for bilingual anchor mapping and mining."""

from __future__ import annotations

import argparse
import json
import sys

from bilingual_embeddings.anchors.mapping import AnchorMapping, build_anchor_mapping, mine_anchors
from bilingual_embeddings.anchors.vectors import read_text_vectors
from bilingual_embeddings.lexicon.io import read_lexicon, write_lexicon


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="biembed-anchors",
        description="Build bilingual embedding anchors from seed lexicons.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  biembed-anchors map --source-vectors bho.vec --target-vectors hin.vec \\
      --lexicon bho-hin.lexicon.tsv --source-lang bho --target-lang hin \\
      --output bho-hin.mapping.npz
  biembed-anchors mine --source-vectors bho.vec --target-vectors hin.vec \\
      --mapping bho-hin.mapping.npz --output bho-hin.anchors.tsv --top-k 5
  biembed anchors mine --source-vectors bho.vec --target-vectors hin.vec \\
      --mapping bho-hin.mapping.npz --output bho-hin.anchors.tsv
""",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    map_cmd = sub.add_parser("map", help="Learn an orthogonal mapping from a seed lexicon.")
    map_cmd.add_argument("--source-vectors", required=True, help="Source word vectors in text format.")
    map_cmd.add_argument("--target-vectors", required=True, help="Target word vectors in text format.")
    map_cmd.add_argument("--lexicon", required=True, help="Canonical TSV seed lexicon.")
    map_cmd.add_argument("--source-lang", required=True, help="Source language code or alias.")
    map_cmd.add_argument("--target-lang", required=True, help="Target language code or alias.")
    map_cmd.add_argument("--output", required=True, help="Output .npz mapping file.")
    map_cmd.add_argument("--min-pairs", type=int, default=2, help="Minimum usable seed pairs. (default: 2)")

    mine_cmd = sub.add_parser("mine", help="Mine nearest-neighbor anchors with a learned mapping.")
    mine_cmd.add_argument("--source-vectors", required=True, help="Source word vectors in text format.")
    mine_cmd.add_argument("--target-vectors", required=True, help="Target word vectors in text format.")
    mine_cmd.add_argument("--mapping", required=True, help="Mapping .npz file produced by 'map'.")
    mine_cmd.add_argument("--output", required=True, help="Output canonical TSV anchors.")
    mine_cmd.add_argument("--top-k", type=int, default=1, help="Neighbors per source word. (default: 1)")
    mine_cmd.add_argument("--min-score", type=float, default=0.0, help="Minimum cosine score. (default: 0)")
    mine_cmd.add_argument(
        "--source-name",
        default="anchors",
        help="Provenance label stored in output TSV. (default: anchors)",
    )
    return parser


def anchors_command() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    try:
        if args.command == "map":
            mapping = build_anchor_mapping(
                read_text_vectors(args.source_vectors),
                read_text_vectors(args.target_vectors),
                read_lexicon(args.lexicon),
                src_lang=args.source_lang,
                tgt_lang=args.target_lang,
                min_pairs=args.min_pairs,
            )
            mapping.save(args.output)
            print(
                json.dumps(
                    {
                        "source_lang": mapping.src_lang,
                        "target_lang": mapping.tgt_lang,
                        "seed_pairs": mapping.seed_pairs,
                        "output": args.output,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        elif args.command == "mine":
            anchors = mine_anchors(
                read_text_vectors(args.source_vectors),
                read_text_vectors(args.target_vectors),
                AnchorMapping.load(args.mapping),
                top_k=args.top_k,
                min_score=args.min_score,
                source_name=args.source_name,
            )
            write_lexicon(anchors, args.output)
        else:
            parser.error(f"unknown command: {args.command}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    anchors_command()
