"""CLI for merging two pretrained models into a bilingual initialization (``biembed-merge-models``)."""

from __future__ import annotations

import argparse
import sys

from bilingual_embeddings.pretrain.model_merger import BilingualizationConfig, ModelMerger


def _build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="biembed-merge-models",
        description=(
            "Merge two monolingual pretrained models into a single bilingual model "
            "whose vocabulary is the union of both tokenizers. "
            "The output can be used as --base-model for any downstream training."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Strategies
  src_base  (default) Keep source model layers; extend vocab with target-only tokens.
            Safe for different architectures. New tokens get target model embeddings.
  average   Require identical architectures. Average shared token embeddings AND
            all transformer layer weights. Best when both models are same size.
  tgt_extend Mirror of src_base: keep target model; extend with source-only tokens.

Examples:
  # Merge IndicBERTv2 (source Indic) + MuRIL (Hindi) for a bho-hin bilingual init
  biembed-merge-models \\
      --src-model ai4bharat/IndicBERTv2-MLM-Sam-TLM \\
      --tgt-model google/muril-base-cased \\
      --output models/merged/bho-hin \\
      --src-language Bhojpuri --tgt-language Hindi

  # Average two same-architecture Indic models
  biembed-merge-models \\
      --src-model ai4bharat/IndicBERTv2-MLM-Sam-TLM \\
      --tgt-model ai4bharat/IndicBERTv2-MLM-only \\
      --output models/merged/indicbert-dual \\
      --strategy average

  # Use the merged model as --base-model for DAPT
  biembed-train --base-model models/merged/bho-hin --pair bho-hin --phase pretrain

  # Use the merged model for joint bilingual training
  biembed-joint-train \\
      --model models/merged/bho-hin \\
      --src-corpus corpora/bho/train.txt \\
      --tgt-corpus corpora/hin/train.txt \\
      --parallel-src corpora/nllb/bho-hin/train.bho \\
      --parallel-tgt corpora/nllb/bho-hin/train.hin \\
      --output models/joint/bho-hin
""",
    )


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    req = parser.add_argument_group("required")
    req.add_argument("--src-model", required=True, metavar="MODEL",
                     help="HuggingFace model ID or path for the source language.")
    req.add_argument("--tgt-model", required=True, metavar="MODEL",
                     help="HuggingFace model ID or path for the target language.")
    req.add_argument("--output", "-o", required=True, metavar="DIR",
                     help="Output directory for the merged model and tokenizer.")

    opt = parser.add_argument_group("options")
    opt.add_argument(
        "--strategy",
        choices=["src_base", "average", "tgt_extend"],
        default="src_base",
        help="Merge strategy (default: src_base). 'average' requires identical architectures.",
    )
    opt.add_argument("--src-language", metavar="NAME",
                     help="Human-readable source language name (for logging).")
    opt.add_argument("--tgt-language", metavar="NAME",
                     help="Human-readable target language name (for logging).")
    opt.add_argument("--max-vocab-size", type=int, metavar="N",
                     help="Cap total merged vocabulary size (default: unlimited).")
    opt.add_argument("--device", default="cpu", metavar="DEVICE",
                     help="Device for loading models, e.g. cpu or cuda. (default: cpu)")


def merge_models_command() -> None:
    parser = _build_parser()
    _add_arguments(parser)
    args = parser.parse_args()

    config = BilingualizationConfig(
        src_model=args.src_model,
        tgt_model=args.tgt_model,
        output_dir=args.output,
        strategy=args.strategy,
        src_language=args.src_language,
        tgt_language=args.tgt_language,
        max_vocab_size=args.max_vocab_size,
        device=args.device,
    )

    try:
        output = ModelMerger(config).merge()
        print(f"Merged model saved to: {output}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    merge_models_command()
