"""CLI for joint bilingual embedding training (``biembed-joint-train``)."""

from __future__ import annotations

import argparse
import sys

from bilingual_embeddings.pretrain.joint_trainer import JointBilingualConfig, JointBilingualTrainer


def _build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="biembed-joint-train",
        description=(
            "Joint bilingual MLM + cross-lingual alignment training. "
            "Trains a single encoder on source MLM, target MLM, and parallel alignment "
            "objectives simultaneously. Unlike Song et al. (2020), there are no sequential "
            "phases and no NMT decoder — a single encoder optimizes all objectives jointly."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Alignment losses
  tlm         (default) Translation Language Modeling: concatenate src+tgt with [SEP]
              and apply standard MLM masking. No special architecture needed.
  contrastive NT-Xent (SimCSE-style): align CLS embeddings of parallel pairs.
              Add --pharaoh-file for additional word-level supervision.

Examples:
  # Basic joint training from MuRIL on bho-hin NLLB data
  biembed-joint-train \\
      --model google/muril-base-cased \\
      --src-corpus corpora/bho/train.txt \\
      --tgt-corpus corpora/hin/train.txt \\
      --parallel-src corpora/nllb/bho-hin/train.bho \\
      --parallel-tgt corpora/nllb/bho-hin/train.hin \\
      --src-lang bho --tgt-lang hin \\
      --output models/joint/bho-hin

  # Start from a merged model (Option 1 output) with contrastive alignment + word supervision
  biembed-joint-train \\
      --model models/merged/bho-hin \\
      --src-corpus corpora/bho/train.txt \\
      --tgt-corpus corpora/hin/train.txt \\
      --parallel-src corpora/nllb/bho-hin/train.bho \\
      --parallel-tgt corpora/nllb/bho-hin/train.hin \\
      --alignment-loss contrastive \\
      --pharaoh-file corpora/nllb/bho-hin/train.pharaoh \\
      --word-align-weight 0.1 \\
      --output models/joint/bho-hin-contrastive

  # IndicBERTv2 as base (best for Indic language pairs)
  biembed-joint-train \\
      --model ai4bharat/IndicBERTv2-MLM-Sam-TLM \\
      --parallel-src corpora/nllb/mai-hin/train.mai \\
      --parallel-tgt corpora/nllb/mai-hin/train.hin \\
      --alignment-loss tlm --alignment-weight 0.7 \\
      --src-mlm-weight 0.15 --tgt-mlm-weight 0.15 \\
      --output models/joint/mai-hin-indicbert

  # Smoke test on CPU (small slice)
  biembed-joint-train --model google/muril-base-cased \\
      --parallel-src corpora/nllb/bho-hin/train.bho \\
      --parallel-tgt corpora/nllb/bho-hin/train.hin \\
      --max-train-samples 200 --epochs 1 --no-fp16 \\
      --output /tmp/joint-smoke
""",
    )


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    req = parser.add_argument_group("required")
    req.add_argument("--model", required=True, metavar="MODEL",
                     help="HuggingFace model ID or path (can be biembed-merge-models output).")
    req.add_argument("--output", "-o", required=True, metavar="DIR",
                     help="Output directory for the trained model.")

    data = parser.add_argument_group("data")
    data.add_argument("--src-corpus", metavar="FILE",
                      help="Monolingual source corpus (one sentence per line).")
    data.add_argument("--tgt-corpus", metavar="FILE",
                      help="Monolingual target corpus (one sentence per line).")
    data.add_argument("--parallel-src", metavar="FILE",
                      help="Source side of the parallel corpus.")
    data.add_argument("--parallel-tgt", metavar="FILE",
                      help="Target side of the parallel corpus.")
    data.add_argument("--pharaoh-file", metavar="FILE",
                      help="Pharaoh word-alignment file for --parallel-src/tgt.")
    data.add_argument("--src-lang", default="src", metavar="LANG",
                      help="Source language code for normalization. (default: src)")
    data.add_argument("--tgt-lang", default="tgt", metavar="LANG",
                      help="Target language code for normalization. (default: tgt)")
    data.add_argument("--max-train-samples", type=int, metavar="N",
                      help="Cap per-stream sentence count (useful for smoke tests).")

    loss = parser.add_argument_group("loss weights")
    loss.add_argument("--src-mlm-weight", type=float, default=0.33, metavar="W",
                      help="Weight for source MLM loss. (default: 0.33)")
    loss.add_argument("--tgt-mlm-weight", type=float, default=0.33, metavar="W",
                      help="Weight for target MLM loss. (default: 0.33)")
    loss.add_argument("--alignment-weight", type=float, default=0.34, metavar="W",
                      help="Weight for cross-lingual alignment loss. (default: 0.34)")
    loss.add_argument("--word-align-weight", type=float, default=0.1, metavar="W",
                      help="Weight for Pharaoh word-alignment supervision. (default: 0.1)")
    loss.add_argument(
        "--alignment-loss",
        choices=["tlm", "contrastive"],
        default="tlm",
        help="Alignment loss type: tlm (TLM masking) or contrastive (NT-Xent on CLS). (default: tlm)",
    )
    loss.add_argument("--temperature", type=float, default=0.07, metavar="T",
                      help="Contrastive softmax temperature. (default: 0.07)")

    train = parser.add_argument_group("training")
    train.add_argument("--epochs", type=int, default=3, metavar="N",
                       help="Training epochs. (default: 3)")
    train.add_argument("--batch-size", type=int, default=16, metavar="N",
                       help="Per-device batch size. (default: 16)")
    train.add_argument("--grad-accum", type=int, default=2, metavar="N",
                       help="Gradient accumulation steps. (default: 2)")
    train.add_argument("--lr", type=float, default=2e-5, metavar="LR",
                       help="Learning rate. (default: 2e-5)")
    train.add_argument("--warmup-steps", type=int, default=500, metavar="N",
                       help="Linear warm-up steps. (default: 500)")
    train.add_argument("--no-fp16", action="store_true",
                       help="Disable mixed-precision training.")
    train.add_argument("--save-steps", type=int, default=1000, metavar="N",
                       help="Save checkpoint every N optimizer steps. (default: 1000)")
    train.add_argument("--save-total-limit", type=int, default=2, metavar="N",
                       help="Max checkpoints to retain. (default: 2)")
    train.add_argument("--seed", type=int, default=42, metavar="N",
                       help="Random seed. (default: 42)")


def joint_train_command() -> None:
    parser = _build_parser()
    _add_arguments(parser)
    args = parser.parse_args()

    config = JointBilingualConfig(
        model_name=args.model,
        output_dir=args.output,
        src_corpus=args.src_corpus,
        tgt_corpus=args.tgt_corpus,
        parallel_src=args.parallel_src,
        parallel_tgt=args.parallel_tgt,
        pharaoh_file=args.pharaoh_file,
        src_lang=args.src_lang,
        tgt_lang=args.tgt_lang,
        src_mlm_weight=args.src_mlm_weight,
        tgt_mlm_weight=args.tgt_mlm_weight,
        alignment_weight=args.alignment_weight,
        word_align_weight=args.word_align_weight,
        alignment_loss=args.alignment_loss,
        contrastive_temperature=args.temperature,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        fp16=not args.no_fp16,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        seed=args.seed,
    )

    try:
        output = JointBilingualTrainer(config, args.src_lang, args.tgt_lang).train(
            max_train_samples=args.max_train_samples,
        )
        print(f"Joint bilingual model saved to: {output}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    joint_train_command()
