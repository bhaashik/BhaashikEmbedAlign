"""CLI for bilingual anchor mapping and mining."""

from __future__ import annotations

import argparse
import json
import sys

from bilingual_embeddings.anchors.mapping import AnchorMapping, build_anchor_mapping, mine_anchors
from bilingual_embeddings.anchors.vectors import (
    read_text_vectors,
    train_hashed_subword_vectors,
    write_text_vectors,
)
from bilingual_embeddings.lexicon.io import read_lexicon, write_lexicon


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bilingual_embeddings.anchors_cli",
        description="Build bilingual embedding anchors from seed lexicons.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python -m bilingual_embeddings.anchors_cli map --source-vectors bho.vec --target-vectors hin.vec \\
      --lexicon bho-hin.lexicon.tsv --source-lang bho --target-lang hin \\
      --output bho-hin.mapping.npz
  python -m bilingual_embeddings.anchors_cli train-fasttext --corpus bho.txt --output bho.vec --dim 100
  python -m bilingual_embeddings.anchors_cli mine --source-vectors bho.vec --target-vectors hin.vec \\
      --mapping bho-hin.mapping.npz --output bho-hin.anchors.tsv --top-k 5
  python -m bilingual_embeddings.anchors_cli export-loss-data --anchors bho-hin.anchors.tsv --output anchors.jsonl
  biembed anchors mine --source-vectors bho.vec --target-vectors hin.vec \\
      --mapping bho-hin.mapping.npz --output bho-hin.anchors.tsv
""",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_cmd = sub.add_parser(
        "train-fasttext",
        help="Train or approximate subword vectors from a corpus.",
    )
    train_cmd.add_argument("--corpus", required=True, help="UTF-8 text corpus.")
    train_cmd.add_argument("--output", required=True, help="Output text-vector file.")
    train_cmd.add_argument("--dim", type=int, default=100, help="Vector dimension. (default: 100)")
    train_cmd.add_argument("--min-count", type=int, default=1, help="Minimum word count. (default: 1)")
    train_cmd.add_argument("--seed", type=int, default=42, help="Deterministic seed. (default: 42)")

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

    export_cmd = sub.add_parser(
        "export-loss-data",
        help="Export anchor TSV entries as JSONL lexical-loss targets.",
    )
    export_cmd.add_argument("--anchors", required=True, help="Canonical TSV anchors.")
    export_cmd.add_argument("--output", required=True, help="Output JSONL file.")
    return parser


def anchors_command() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    try:
        if args.command == "train-fasttext":
            store = train_hashed_subword_vectors(
                args.corpus,
                dim=args.dim,
                min_count=args.min_count,
                seed=args.seed,
            )
            write_text_vectors(store, args.output)
            print(json.dumps({"words": len(store.words), "dim": store.dim, "output": args.output}, indent=2, sort_keys=True))
        elif args.command == "map":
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
        elif args.command == "export-loss-data":
            output = []
            for entry in read_lexicon(args.anchors):
                output.append(
                    {
                        "src_word": entry.src_word,
                        "tgt_word": entry.tgt_word,
                        "src_lang": entry.src_lang,
                        "tgt_lang": entry.tgt_lang,
                        "score": entry.score,
                    }
                )
            from pathlib import Path

            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output),
                encoding="utf-8",
            )
        else:
            parser.error(f"unknown command: {args.command}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    anchors_command()
