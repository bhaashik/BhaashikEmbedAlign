"""CLI for bilingual dictionary and word-alignment evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

from bilingual_embeddings.dictionary.evaluator import DictionaryEvaluator
from bilingual_embeddings.evaluation.alignment import (
    alignment_metrics,
    read_pharaoh_alignment_file,
)
from bilingual_embeddings.evaluation.lexicon import evaluate_lexicon
from bilingual_embeddings.evaluation.reports import write_markdown_report
from bilingual_embeddings.evaluation.tokenization import evaluate_tokenization_file
from bilingual_embeddings.lexicon.io import read_lexicon


GeneratedDict = Dict[str, List[Tuple[str, float]]]
GoldDict = Dict[str, Set[str]]


def _build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="python -m bilingual_embeddings.evaluate_cli",
        description="Evaluate generated bilingual dictionaries or word alignments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python -m bilingual_embeddings.evaluate_cli --generated predictions.tsv --gold gold.tsv
  python -m bilingual_embeddings.evaluate_cli --generated predictions.json --gold gold.json --format json
  python -m bilingual_embeddings.evaluate_cli --generated predictions.tsv --gold gold.tsv --k 1,5,10 --output metrics.json
  python -m bilingual_embeddings.evaluate_cli --task alignment --predicted pred.align --sure sure.align --possible possible.align
  python -m bilingual_embeddings.evaluate_cli --task lexicon --predicted-lexicon mined.tsv --gold-lexicon gold.tsv
  python -m bilingual_embeddings.evaluate_cli --task tokenization --tokenizer bert-base-multilingual-cased --text bho.txt
  python -m bilingual_embeddings.evaluate_cli --task ablation-report --metrics baseline.json strong.json --output report.md
  biembed-evaluate --task alignment --predicted pred.align --sure sure.align

Accepted TSV formats:
  generated: source<TAB>target[<TAB>score]
  gold:      source<TAB>target

JSON formats:
  generated: {"src": [["tgt", 0.9], ["alt", 0.7]]} or {"src": ["tgt", "alt"]}
  gold:      {"src": ["tgt", "alt"]}

Alignment format:
  Pharaoh links, one sentence per line: 0-0 1-2 2-1
""",
    )


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--task",
        choices=["dictionary", "alignment", "lexicon", "tokenization", "ablation-report"],
        default="dictionary",
        help="Evaluation task. (default: dictionary)",
    )
    parser.add_argument("--generated", help="Generated dictionary (.tsv or .json).")
    parser.add_argument("--gold", help="Gold dictionary (.tsv or .json).")
    parser.add_argument("--predicted", help="Predicted Pharaoh alignment file for --task alignment.")
    parser.add_argument("--sure", help="Sure gold Pharaoh alignment file for --task alignment.")
    parser.add_argument(
        "--possible",
        help="Optional possible gold Pharaoh alignment file. Defaults to --sure.",
    )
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
    parser.add_argument("--predicted-lexicon", help="Predicted canonical TSV lexicon for --task lexicon.")
    parser.add_argument("--gold-lexicon", help="Gold canonical TSV lexicon for --task lexicon.")
    parser.add_argument("--tokenizer", help="Hugging Face tokenizer path/name for --task tokenization.")
    parser.add_argument("--text", help="UTF-8 text file for --task tokenization.")
    parser.add_argument(
        "--metrics",
        nargs="+",
        help="JSON metric files for --task ablation-report.",
    )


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
        if args.task == "alignment":
            if not args.predicted or not args.sure:
                parser.error("--task alignment requires --predicted and --sure")
            possible = (
                read_pharaoh_alignment_file(args.possible)
                if args.possible
                else None
            )
            metrics = alignment_metrics(
                read_pharaoh_alignment_file(args.predicted),
                read_pharaoh_alignment_file(args.sure),
                possible,
            ).to_dict()
            payload = json.dumps(metrics, indent=2, sort_keys=True)
            if args.output:
                output_path = Path(args.output)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(payload + "\n", encoding="utf-8")
            else:
                print(payload)
            return

        if args.task == "lexicon":
            if not args.predicted_lexicon or not args.gold_lexicon:
                parser.error("--task lexicon requires --predicted-lexicon and --gold-lexicon")
            k_values = [int(value.strip()) for value in args.k.split(",") if value.strip()]
            metrics = evaluate_lexicon(
                read_lexicon(args.predicted_lexicon),
                read_lexicon(args.gold_lexicon),
                k_values=k_values,
            ).to_dict()
            payload = json.dumps(metrics, indent=2, sort_keys=True)
            if args.output:
                output_path = Path(args.output)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(payload + "\n", encoding="utf-8")
            else:
                print(payload)
            return

        if args.task == "tokenization":
            if not args.tokenizer or not args.text:
                parser.error("--task tokenization requires --tokenizer and --text")
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise ImportError("tokenization evaluation requires transformers") from exc
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
            metrics = evaluate_tokenization_file(tokenizer, args.text).to_dict()
            payload = json.dumps(metrics, indent=2, sort_keys=True)
            if args.output:
                output_path = Path(args.output)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(payload + "\n", encoding="utf-8")
            else:
                print(payload)
            return

        if args.task == "ablation-report":
            if not args.metrics or not args.output:
                parser.error("--task ablation-report requires --metrics and --output")
            sections = {
                Path(path).stem: json.loads(Path(path).read_text(encoding="utf-8"))
                for path in args.metrics
            }
            write_markdown_report("BilingualEmbeddings Ablation Report", sections, args.output)
            return

        if not args.generated or not args.gold:
            parser.error("--task dictionary requires --generated and --gold")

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
