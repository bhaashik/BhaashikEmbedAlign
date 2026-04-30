"""CLI for bilingual dictionary evaluation (``biembed-evaluate``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

from bilingual_embeddings.dictionary.evaluator import DictionaryEvaluator


GeneratedDict = Dict[str, List[Tuple[str, float]]]
GoldDict = Dict[str, Set[str]]


def _build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="biembed-evaluate",
        description="Evaluate a generated bilingual dictionary against a gold dictionary.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  biembed-evaluate --generated predictions.tsv --gold gold.tsv
  biembed-evaluate --generated predictions.json --gold gold.json --format json
  biembed-evaluate --generated predictions.tsv --gold gold.tsv --k 1,5,10 --output metrics.json

Accepted TSV formats:
  generated: source<TAB>target[<TAB>score]
  gold:      source<TAB>target

JSON formats:
  generated: {"src": [["tgt", 0.9], ["alt", 0.7]]} or {"src": ["tgt", "alt"]}
  gold:      {"src": ["tgt", "alt"]}
""",
    )


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--generated", required=True, help="Generated dictionary (.tsv or .json).")
    parser.add_argument("--gold", required=True, help="Gold dictionary (.tsv or .json).")
    parser.add_argument(
        "--format",
        choices=["auto", "tsv", "json"],
        default="auto",
        help="Input format. (default: auto from file extension)",
    )
    parser.add_argument(
        "--k",
        default="1,5,10",
        help="Comma-separated k values for precision@k. (default: 1,5,10)",
    )
    parser.add_argument("--output", "-o", help="Optional JSON metrics output path.")


def _detect_format(path: str, requested: str) -> str:
    if requested != "auto":
        return requested
    return "json" if Path(path).suffix.lower() == ".json" else "tsv"


def _load_generated(path: str, fmt: str) -> GeneratedDict:
    if fmt == "json":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        generated: GeneratedDict = {}
        for source, entries in raw.items():
            parsed = []
            for entry in entries:
                if isinstance(entry, (list, tuple)):
                    parsed.append((str(entry[0]), float(entry[1]) if len(entry) > 1 else 1.0))
                else:
                    parsed.append((str(entry), 1.0))
            generated[str(source)] = parsed
        return generated

    generated = {}
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            raise ValueError(f"{path}:{line_number}: expected source<TAB>target[<TAB>score]")
        score = float(parts[2]) if len(parts) > 2 and parts[2] else 1.0
        generated.setdefault(parts[0], []).append((parts[1], score))
    return generated


def _load_gold(path: str, fmt: str) -> GoldDict:
    if fmt == "json":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return {str(source): {str(target) for target in targets} for source, targets in raw.items()}

    gold = {}
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            raise ValueError(f"{path}:{line_number}: expected source<TAB>target")
        gold.setdefault(parts[0], set()).add(parts[1])
    return gold


def evaluate_command() -> None:
    parser = _build_parser()
    _add_arguments(parser)
    args = parser.parse_args()

    try:
        k_values = [int(value.strip()) for value in args.k.split(",") if value.strip()]
        if not k_values:
            raise ValueError("--k must contain at least one integer")

        generated_fmt = _detect_format(args.generated, args.format)
        gold_fmt = _detect_format(args.gold, args.format)
        metrics = DictionaryEvaluator({}).evaluate(
            _load_generated(args.generated, generated_fmt),
            _load_gold(args.gold, gold_fmt),
            k_values=k_values,
        )

        payload = json.dumps(metrics, indent=2, sort_keys=True)
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    evaluate_command()
