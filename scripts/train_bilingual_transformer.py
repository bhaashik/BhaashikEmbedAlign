#!/usr/bin/env python3
"""End-to-end bilingual transformer training pipeline.

Implements the adapted Song et al. (2020) "Towards Better Word Alignment in
Transformer" pipeline:

  Phase 1 (pretrain) — Domain-Adaptive MLM Pre-Training (DAPT)
      Continue MLM pre-training of MuRIL (or another multilingual model) on
      the monolingual sides of the language-pair corpus.

  Phase 2 (nmt) — NMT Fine-Tuning
      Fine-tune an encoder-decoder NMT model on the parallel corpus,
      initializing the encoder (and decoder) from the DAPT checkpoint.

  Phase 3 (align) — Alignment Layer Training
      Add the dedicated alignment layer on top of the NMT decoder and
      train with combined NMT loss + concentration loss.

Estimated wall-clock times per epoch (mai-hin, ~550 K pairs, MuRIL-base-cased)
-------------------------------------------------------------------------------
Hardware              | Phase 1 DAPT | Phase 2 NMT  | Phase 3 Align
----------------------|:------------:|:------------:|:-------------:
HPC A100 40 GB        | 20–45 min    | 30–60 min    | 20–40 min
Titan V 12 GB         | 50–90 min    | 60–120 min   | 45–90 min
GTX 1070 8 GB (i7)    | 90–180 min   | 120–240 min  | 90–180 min
Colab T4 15 GB        | 40–80 min    | 50–100 min   | 35–70 min

Recommended batch sizes by GPU:
  HPC A100  : --pretrain-batch-size 64 --nmt-batch-size 32 --align-batch-size 16
  Titan V   : --pretrain-batch-size 32 --nmt-batch-size 16 --align-batch-size 8
  GTX 1070  : --pretrain-batch-size 8  --nmt-batch-size 4  --align-batch-size 4  --freeze-nmt
  Colab T4  : --pretrain-batch-size 32 --nmt-batch-size 16 --align-batch-size 8

Usage examples
--------------

# Corpora downloaded by NLPLowResLangDataCollection:
#   export BHAASHIK_LOWRES_DATA_ROOT="$HOME/nlp_resources"
#   Parallel data lives at $BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/{pair}/
#
# Single parallel corpus drives all three phases:
python scripts/train_bilingual_transformer.py \\
    --corpus-src "$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/hi-mai/NLLB.hi-mai.mai" \\
    --corpus-tgt "$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/hi-mai/NLLB.hi-mai.hi" \\
    --use-parallel-for-training \\
    --pair mai-hin \\
    --output-root "$BASE_DIR/models/bilingual" \\
    --phase all \\
    --device cuda

# Legacy local input path (NLLB data downloaded inside the repo):
python scripts/train_bilingual_transformer.py \\
    --corpus-src input/nllb-parallel/hi-mai/NLLB.hi-mai.mai \\
    --corpus-tgt input/nllb-parallel/hi-mai/NLLB.hi-mai.hi \\
    --use-parallel-for-training \\
    --pair mai-hin \\
    --phase all \\
    --device cuda

# Separate mono files + parallel, custom shared BPE vocab:
python scripts/train_bilingual_transformer.py \\
    --mono-src mono_mai.txt --mono-tgt mono_hi.txt \\
    --parallel-src par_mai.txt --parallel-tgt par_hi.txt \\
    --shared-vocab --shared-vocab-size 40000 \\
    --pair mai-hin \\
    --phase all \\
    --device cuda

# Smoke-test a single phase on CPU with small data:
python scripts/train_bilingual_transformer.py \\
    --corpus-src input/nllb-parallel/hi-mai/NLLB.hi-mai.mai \\
    --corpus-tgt input/nllb-parallel/hi-mai/NLLB.hi-mai.hi \\
    --use-parallel-for-training \\
    --pair mai-hin \\
    --phase pretrain \\
    --pretrain-epochs 1 \\
    --max-train-samples 5000 \\
    --device cpu

# Alignment fine-tuning with lexical supervision from a canonical lexicon TSV:
python scripts/train_bilingual_transformer.py \\
    --corpus-src "$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.bho" \\
    --corpus-tgt "$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.hin" \\
    --use-parallel-for-training \\
    --pair bho-hin \\
    --phase align \\
    --alignment-lexicon "$BHAASHIK_LOWRES_DATA_ROOT/dictionaries/bho-hin/seed.tsv" \\
    --alignment-lexical-loss-weight 0.1 \\
    --device cuda

# Config-driven Indic run with tokenizer extension, MLM/TLM lexical loss,
# teacher distillation, and checkpoint resume:
python scripts/train_bilingual_transformer.py \\
    --config configs/indic_lowres_alignment.strong.yaml \\
    --phase all \\
    --tokenizer-mode extend \\
    --pretrain-objective mlm_tlm_lexical \\
    --teacher-model bert-base-multilingual-cased \\
    --distillation-weight 0.05 \\
    --alignment-supervision-path "$BHAASHIK_LOWRES_DATA_ROOT/dictionaries/mai-hin/seed.tsv" \\
    --ablation-name tokenizer-anchors-distillation \\
    --resume-from-checkpoint latest \\
    --device cuda

# Resume all long-running phases from the latest checkpoint under output-root/pair:
python scripts/train_bilingual_transformer.py \\
    --corpus-src "$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.bho" \\
    --corpus-tgt "$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.hin" \\
    --use-parallel-for-training \\
    --pair bho-hin \\
    --phase all \\
    --resume-from-checkpoint latest \\
    --device cuda
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to sys.path so imports work without pip install
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="train_bilingual_transformer.py",
        description="Train MuRIL-based bilingual NMT + alignment layer "
                    "(Song et al. 2020 adapted pipeline).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ------------------------------------------------------------------ #
    # Corpus                                                               #
    # ------------------------------------------------------------------ #
    corpus_grp = p.add_argument_group("Corpus (choose one mode)")
    corpus_grp.add_argument(
        "--corpus-src", metavar="FILE",
        help="Source side of the parallel corpus.  "
             "Used as mono data (DAPT) + parallel data (NMT/align) when "
             "--use-parallel-for-training is set.  "
             "When using NLPLowResLangDataCollection, set BHAASHIK_LOWRES_DATA_ROOT and "
             "pass $BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/{pair}/NLLB.{pair}.{src}.",
    )
    corpus_grp.add_argument(
        "--corpus-tgt", metavar="FILE",
        help="Target side of the parallel corpus (see --corpus-src).",
    )
    corpus_grp.add_argument(
        "--use-parallel-for-training", action="store_true",
        help="Extract monolingual sides from the parallel corpus for DAPT "
             "and use the full parallel corpus for NMT/align training.",
    )
    corpus_grp.add_argument(
        "--mono-src", metavar="FILE",
        help="Source monolingual corpus for DAPT (if not using --use-parallel-for-training).",
    )
    corpus_grp.add_argument(
        "--mono-tgt", metavar="FILE",
        help="Target monolingual corpus for DAPT.",
    )
    corpus_grp.add_argument(
        "--parallel-src", metavar="FILE",
        help="Source side of the parallel corpus for NMT/align phases.",
    )
    corpus_grp.add_argument(
        "--parallel-tgt", metavar="FILE",
        help="Target side of the parallel corpus for NMT/align phases.",
    )

    # ------------------------------------------------------------------ #
    # Vocabulary                                                           #
    # ------------------------------------------------------------------ #
    vocab_grp = p.add_argument_group("Vocabulary")
    vocab_grp.add_argument(
        "--shared-vocab", action="store_true", default=False,
        help="Train a new BPE tokenizer on combined src+tgt monolingual data "
             "(follows the paper; only recommended for large corpora).",
    )
    vocab_grp.add_argument(
        "--no-shared-vocab", action="store_false", dest="shared_vocab",
        help="Reuse the base model's tokenizer (default).",
    )
    vocab_grp.add_argument(
        "--shared-vocab-size", type=int, default=40_000, metavar="N",
        help="Vocabulary size when --shared-vocab is set. (default: 40000)",
    )
    vocab_grp.add_argument(
        "--tokenizer-mode",
        choices=["reuse", "shared", "extend"],
        default="reuse",
        help="Tokenizer strategy. 'shared' enables --shared-vocab; 'extend' expects tokenizer extension artifacts. (default: reuse)",
    )
    vocab_grp.add_argument(
        "--tokenizer-candidates",
        metavar="JSONL",
        help="Tokenizer extension candidate JSONL produced by biembed-tokenizer select.",
    )

    # ------------------------------------------------------------------ #
    # Model & pipeline                                                     #
    # ------------------------------------------------------------------ #
    model_grp = p.add_argument_group("Model & pipeline")
    model_grp.add_argument(
        "--pair", metavar="PAIR", default="pair",
        help="Language pair name used for output directory naming, e.g. mai-hin.",
    )
    model_grp.add_argument("--config", metavar="FILE", help="Optional YAML/JSON config file.")
    model_grp.add_argument(
        "--profile",
        default="default",
        metavar="NAME",
        help="Pipeline profile name for metadata/logging, e.g. indic-lowres.",
    )
    model_grp.add_argument(
        "--base-model", default="google/muril-base-cased", metavar="MODEL",
        help="HuggingFace model to start from. (default: google/muril-base-cased)",
    )
    model_grp.add_argument(
        "--output-root", default="models", metavar="DIR",
        help="Root directory for all saved models. (default: models/ inside repo). "
             "Use $BASE_DIR/models/bilingual to store under the shared nlp_resources root.",
    )
    model_grp.add_argument(
        "--phase", choices=["pretrain", "nmt", "align", "all"], default="all",
        help="Which phase(s) to run. (default: all)",
    )
    model_grp.add_argument(
        "--device", default="cpu", metavar="DEVICE",
        help="PyTorch device: cpu, cuda, cuda:0 … (default: cpu)",
    )
    model_grp.add_argument(
        "--src-lang", default="src", metavar="LANG",
        help="Source language code for logging (e.g. mai, bho).",
    )
    model_grp.add_argument(
        "--tgt-lang", default="tgt", metavar="LANG",
        help="Target language code for logging (e.g. hin, hi).",
    )

    # ------------------------------------------------------------------ #
    # DAPT hyperparameters                                                 #
    # ------------------------------------------------------------------ #
    dapt_grp = p.add_argument_group("DAPT (Phase 1) hyperparameters")
    dapt_grp.add_argument("--pretrain-epochs", type=int, default=3, metavar="N")
    dapt_grp.add_argument("--pretrain-batch-size", type=int, default=32, metavar="N")
    dapt_grp.add_argument("--pretrain-lr", type=float, default=2e-5, metavar="LR")
    dapt_grp.add_argument("--mlm-probability", type=float, default=0.15, metavar="P")
    dapt_grp.add_argument(
        "--pretrain-objective",
        choices=["mlm", "tlm", "mlm_tlm", "mlm_tlm_lexical"],
        default="mlm",
        help="Continued-pretraining objective. (default: mlm)",
    )
    dapt_grp.add_argument("--tlm-probability", type=float, default=0.5, metavar="P")
    dapt_grp.add_argument("--lexicon-path", metavar="TSV", help="Lexicon TSV for lexical pretraining.")
    dapt_grp.add_argument("--lexical-loss-weight", type=float, default=0.1, metavar="FLOAT")
    dapt_grp.add_argument("--teacher-model", metavar="MODEL", help="Optional teacher model for distillation.")
    dapt_grp.add_argument("--distillation-weight", type=float, default=0.0, metavar="FLOAT")
    dapt_grp.add_argument(
        "--pretrain-save-steps", type=int, default=1_000, metavar="N",
        help="Save DAPT checkpoint every N optimizer steps. (default: 1000)",
    )

    # ------------------------------------------------------------------ #
    # NMT hyperparameters                                                  #
    # ------------------------------------------------------------------ #
    nmt_grp = p.add_argument_group("NMT fine-tuning (Phase 2) hyperparameters")
    nmt_grp.add_argument("--nmt-epochs", type=int, default=5, metavar="N")
    nmt_grp.add_argument("--nmt-batch-size", type=int, default=16, metavar="N")
    nmt_grp.add_argument("--nmt-lr", type=float, default=5e-5, metavar="LR")
    nmt_grp.add_argument(
        "--nmt-save-steps", type=int, default=1_000, metavar="N",
        help="Save NMT checkpoint every N optimizer steps. (default: 1000)",
    )

    # ------------------------------------------------------------------ #
    # Alignment layer hyperparameters                                      #
    # ------------------------------------------------------------------ #
    align_grp = p.add_argument_group("Alignment layer (Phase 3) hyperparameters")
    align_grp.add_argument("--align-epochs", type=int, default=3, metavar="N")
    align_grp.add_argument("--align-batch-size", type=int, default=8, metavar="N")
    align_grp.add_argument("--align-lr", type=float, default=2e-5, metavar="LR")
    align_grp.add_argument(
        "--lambda-conc", type=float, default=0.1, metavar="FLOAT",
        help="Weight for the concentration loss. (default: 0.1)",
    )
    align_grp.add_argument(
        "--freeze-nmt", action="store_true",
        help="Freeze NMT weights; only train the alignment layer parameters.",
    )
    align_grp.add_argument(
        "--alignment-lexicon", metavar="TSV",
        help="Canonical seed lexicon TSV for lexical alignment supervision.",
    )
    align_grp.add_argument(
        "--alignment-supervision-path",
        metavar="TSV",
        help="Alias for --alignment-lexicon for config compatibility.",
    )
    align_grp.add_argument(
        "--alignment-lexical-loss-weight", type=float, default=0.0, metavar="FLOAT",
        help="Weight for lexical alignment supervision. Requires --alignment-lexicon.",
    )
    align_grp.add_argument(
        "--align-save-steps", type=int, default=1_000, metavar="N",
        help="Save alignment checkpoint every N optimizer steps. Use 0 to disable step checkpoints. (default: 1000)",
    )
    align_grp.add_argument(
        "--align-save-every-n-epochs", type=int, default=1, metavar="N",
        help="Save alignment checkpoint every N epochs. (default: 1)",
    )

    # ------------------------------------------------------------------ #
    # Misc                                                                 #
    # ------------------------------------------------------------------ #
    p.add_argument(
        "--max-train-samples", type=int, default=None, metavar="N",
        help="Cap total training examples per phase (useful for smoke tests).",
    )
    p.add_argument("--no-fp16", action="store_true",
                   help="Disable fp16 (required on CPU or Pascal GPU without bf16 support).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--anchor-embeddings-dir", metavar="DIR", help="Directory containing anchor vector/mapping artifacts.")
    p.add_argument("--ablation-name", metavar="NAME", help="Experiment/ablation label for reports and logs.")
    p.add_argument(
        "--resume-from-checkpoint",
        nargs="?",
        const="latest",
        default=None,
        metavar="PATH|latest",
        help=(
            "Resume long-running phases from checkpoints. Use without a value or "
            "with 'latest' to use each phase's latest checkpoint; pass an explicit "
            "checkpoint path when running a single phase."
        ),
    )
    p.add_argument(
        "--save-total-limit",
        type=int,
        default=2,
        metavar="N",
        help="Maximum Hugging Face checkpoints to keep for pretrain/NMT. Use 0 to keep all. (default: 2)",
    )

    return p


# ---------------------------------------------------------------------------
# Phase runners
# ---------------------------------------------------------------------------


def run_pretrain(args, pretrain_dir: str) -> str:
    from bilingual_embeddings.pretrain.config import PretrainConfig
    from bilingual_embeddings.pretrain.mlm_trainer import BilingualMLMTrainer

    fp16 = not args.no_fp16 and (args.device != "cpu")
    save_total_limit = None if args.save_total_limit == 0 else args.save_total_limit
    resume_from_checkpoint = _phase_resume(args, pretrain_dir)
    shared_vocab = args.shared_vocab or args.tokenizer_mode == "shared"

    if args.use_parallel_for_training:
        cfg = PretrainConfig(
            model_name=args.base_model,
            output_dir=pretrain_dir,
            corpus_src=args.corpus_src,
            corpus_tgt=args.corpus_tgt,
            use_parallel_for_training=True,
            objective=args.pretrain_objective,
            tlm_probability=args.tlm_probability,
            lexicon_path=args.lexicon_path,
            lexical_loss_weight=args.lexical_loss_weight,
            teacher_model_name=args.teacher_model,
            distillation_weight=args.distillation_weight,
            shared_vocab=shared_vocab,
            shared_vocab_size=args.shared_vocab_size,
            vocab_output_dir=str(Path(args.output_root) / args.pair / "vocab") if shared_vocab else None,
            mlm_probability=args.mlm_probability,
            num_train_epochs=args.pretrain_epochs,
            per_device_train_batch_size=args.pretrain_batch_size,
            learning_rate=args.pretrain_lr,
            fp16=fp16,
            save_steps=args.pretrain_save_steps,
            save_total_limit=save_total_limit,
            resume_from_checkpoint=resume_from_checkpoint,
            seed=args.seed,
        )
    else:
        cfg = PretrainConfig(
            model_name=args.base_model,
            output_dir=pretrain_dir,
            src_corpus=args.mono_src,
            tgt_corpus=args.mono_tgt,
            corpus_src=args.parallel_src,
            corpus_tgt=args.parallel_tgt,
            use_parallel_for_training=False,
            objective=args.pretrain_objective,
            tlm_probability=args.tlm_probability,
            lexicon_path=args.lexicon_path,
            lexical_loss_weight=args.lexical_loss_weight,
            teacher_model_name=args.teacher_model,
            distillation_weight=args.distillation_weight,
            shared_vocab=shared_vocab,
            shared_vocab_size=args.shared_vocab_size,
            vocab_output_dir=str(Path(args.output_root) / args.pair / "vocab") if shared_vocab else None,
            mlm_probability=args.mlm_probability,
            num_train_epochs=args.pretrain_epochs,
            per_device_train_batch_size=args.pretrain_batch_size,
            learning_rate=args.pretrain_lr,
            fp16=fp16,
            save_steps=args.pretrain_save_steps,
            save_total_limit=save_total_limit,
            resume_from_checkpoint=resume_from_checkpoint,
            seed=args.seed,
        )

    trainer = BilingualMLMTrainer(cfg, src_lang=args.src_lang, tgt_lang=args.tgt_lang)
    saved_path = trainer.train(max_train_samples=args.max_train_samples)
    logger.info("DAPT complete → %s", saved_path)
    return saved_path


def run_nmt(args, encoder_path: str, nmt_dir: str) -> str:
    from bilingual_embeddings.nmt.trainer import NMTConfig, NMTTrainer

    fp16 = not args.no_fp16 and (args.device != "cpu")
    save_total_limit = None if args.save_total_limit == 0 else args.save_total_limit
    resume_from_checkpoint = _phase_resume(args, nmt_dir)

    src_file = args.corpus_src if args.use_parallel_for_training else args.parallel_src
    tgt_file = args.corpus_tgt if args.use_parallel_for_training else args.parallel_tgt

    cfg = NMTConfig(
        encoder_path=encoder_path,
        output_dir=nmt_dir,
        corpus_src=src_file,
        corpus_tgt=tgt_file,
        num_train_epochs=args.nmt_epochs,
        per_device_train_batch_size=args.nmt_batch_size,
        learning_rate=args.nmt_lr,
        fp16=fp16,
        save_steps=args.nmt_save_steps,
        save_total_limit=save_total_limit,
        resume_from_checkpoint=resume_from_checkpoint,
        seed=args.seed,
    )
    trainer = NMTTrainer(cfg, src_lang=args.src_lang, tgt_lang=args.tgt_lang)
    saved_path = trainer.train(max_train_samples=args.max_train_samples)
    logger.info("NMT fine-tuning complete → %s", saved_path)
    return saved_path


def run_align(args, nmt_path: str, align_dir: str) -> str:
    from bilingual_embeddings.alignment.alignment_trainer import (
        AlignmentTrainer,
        AlignmentTrainerConfig,
    )

    fp16 = not args.no_fp16 and (args.device != "cpu")
    resume_from_checkpoint = _phase_resume(args, align_dir)

    src_file = args.corpus_src if args.use_parallel_for_training else args.parallel_src
    tgt_file = args.corpus_tgt if args.use_parallel_for_training else args.parallel_tgt
    alignment_lexicon = args.alignment_lexicon or args.alignment_supervision_path

    cfg = AlignmentTrainerConfig(
        nmt_model_path=nmt_path,
        output_dir=align_dir,
        corpus_src=src_file,
        corpus_tgt=tgt_file,
        lambda_conc=args.lambda_conc,
        num_train_epochs=args.align_epochs,
        per_device_train_batch_size=args.align_batch_size,
        learning_rate=args.align_lr,
        fp16=fp16,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        freeze_nmt=args.freeze_nmt,
        lexicon_path=alignment_lexicon,
        lexical_loss_weight=args.alignment_lexical_loss_weight,
        save_steps=args.align_save_steps,
        save_every_n_epochs=args.align_save_every_n_epochs,
        resume_from_checkpoint=resume_from_checkpoint,
    )
    trainer = AlignmentTrainer(cfg)
    saved_path = trainer.train()
    logger.info("Alignment training complete → %s", saved_path)
    return saved_path


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _require_corpus(args) -> None:
    """Validate that necessary corpus paths are provided."""
    if args.use_parallel_for_training:
        if not args.corpus_src or not args.corpus_tgt:
            raise SystemExit(
                "Error: --use-parallel-for-training requires --corpus-src and --corpus-tgt."
            )
    else:
        # Check phase-specific requirements
        if args.phase in ("pretrain", "all"):
            if not args.mono_src or not args.mono_tgt:
                raise SystemExit(
                    "Error: DAPT phase requires --mono-src and --mono-tgt "
                    "(or use --use-parallel-for-training)."
                )
        if args.phase in ("nmt", "align", "all"):
            if not args.parallel_src or not args.parallel_tgt:
                raise SystemExit(
                    "Error: NMT/align phases require --parallel-src and --parallel-tgt "
                    "(or use --use-parallel-for-training)."
                )


def _load_config_file(path: str) -> dict:
    """Load a YAML or JSON config file."""
    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("Error: YAML config files require PyYAML.") from exc
    return yaml.safe_load(text) or {}


def _flatten_config(config: dict) -> dict:
    """Map supported config-file fields to argparse destination names."""
    paths = config.get("paths", {}) or {}
    pretrain = config.get("pretrain", {}) or {}
    nmt = config.get("nmt", {}) or {}
    alignment = config.get("alignment", {}) or {}
    tokenizer = config.get("tokenizer", {}) or {}
    evaluation = config.get("evaluation", {}) or {}
    mapped = {
        "profile": config.get("profile"),
        "pair": config.get("pair"),
        "phase": config.get("phase"),
        "src_lang": config.get("src_lang"),
        "tgt_lang": config.get("tgt_lang"),
        "output_root": paths.get("output_root"),
        "corpus_src": paths.get("parallel_src"),
        "corpus_tgt": paths.get("parallel_tgt"),
        "use_parallel_for_training": config.get("use_parallel_for_training") or pretrain.get("use_parallel_for_training"),
        "parallel_src": paths.get("parallel_src"),
        "parallel_tgt": paths.get("parallel_tgt"),
        "mono_src": paths.get("mono_src"),
        "mono_tgt": paths.get("mono_tgt"),
        "base_model": pretrain.get("base_model"),
        "pretrain_objective": pretrain.get("objective"),
        "tlm_probability": pretrain.get("tlm_probability"),
        "mlm_probability": pretrain.get("mlm_probability"),
        "lexicon_path": pretrain.get("lexicon_path") or paths.get("lexicon"),
        "lexical_loss_weight": pretrain.get("lexical_loss_weight"),
        "teacher_model": pretrain.get("teacher_model_name"),
        "distillation_weight": pretrain.get("distillation_weight"),
        "pretrain_epochs": pretrain.get("epochs"),
        "pretrain_batch_size": pretrain.get("batch_size"),
        "pretrain_lr": pretrain.get("learning_rate"),
        "pretrain_save_steps": pretrain.get("save_steps"),
        "save_total_limit": pretrain.get("save_total_limit") or nmt.get("save_total_limit"),
        "nmt_epochs": nmt.get("epochs"),
        "nmt_batch_size": nmt.get("batch_size"),
        "nmt_lr": nmt.get("learning_rate"),
        "nmt_save_steps": nmt.get("save_steps"),
        "lambda_conc": alignment.get("lambda_conc"),
        "alignment_lexical_loss_weight": alignment.get("lexical_loss_weight"),
        "freeze_nmt": alignment.get("freeze_nmt"),
        "align_epochs": alignment.get("epochs"),
        "align_batch_size": alignment.get("batch_size"),
        "align_lr": alignment.get("learning_rate"),
        "align_save_steps": alignment.get("save_steps"),
        "align_save_every_n_epochs": alignment.get("save_every_n_epochs"),
        "alignment_lexicon": alignment.get("lexicon_path") or paths.get("lexicon"),
        "alignment_supervision_path": alignment.get("alignment_supervision_path"),
        "tokenizer_mode": tokenizer.get("mode"),
        "tokenizer_candidates": tokenizer.get("candidates"),
        "anchor_embeddings_dir": paths.get("anchor_embeddings_dir"),
        "ablation_name": evaluation.get("ablation_name"),
        "max_train_samples": config.get("max_train_samples") or alignment.get("max_train_samples") or pretrain.get("max_train_samples"),
    }
    resume = (
        pretrain.get("resume_from_checkpoint")
        or nmt.get("resume_from_checkpoint")
        or alignment.get("resume_from_checkpoint")
    )
    if resume:
        mapped["resume_from_checkpoint"] = resume
    return {key: value for key, value in mapped.items() if value is not None}


def _apply_config_defaults(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """Apply config values only where the CLI kept parser defaults."""
    if not args.config:
        return args
    defaults = parser.parse_args([])
    for key, value in _flatten_config(_load_config_file(args.config)).items():
        if hasattr(args, key) and getattr(args, key) == getattr(defaults, key, None):
            setattr(args, key, value)
    if args.tokenizer_mode == "shared":
        args.shared_vocab = True
    if args.tokenizer_mode == "extend" and args.tokenizer_candidates:
        logger.info("Tokenizer extension candidates configured: %s", args.tokenizer_candidates)
    return args


def _phase_resume(args, phase_output_dir: str) -> bool | str | None:
    """Map CLI resume option to a trainer resume value for one phase."""
    del phase_output_dir
    value = args.resume_from_checkpoint
    if not value:
        return None
    if value == "latest":
        return True
    return value


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    args = _apply_config_defaults(parser, args)
    _require_corpus(args)

    output_root = Path(args.output_root) / args.pair
    pretrain_dir = str(output_root / "pretrain")
    nmt_dir = str(output_root / "nmt")
    align_dir = str(output_root / "aligned")

    encoder_path = args.base_model

    logger.info("=" * 60)
    logger.info("Bilingual Transformer Training — pair=%s  phase=%s", args.pair, args.phase)
    logger.info("Profile: %s  ablation=%s", args.profile, args.ablation_name)
    logger.info("Base model: %s", args.base_model)
    logger.info("=" * 60)

    if args.phase in ("pretrain", "all"):
        logger.info("--- Phase 1: DAPT ---")
        encoder_path = run_pretrain(args, pretrain_dir)

    if args.phase in ("nmt", "all"):
        logger.info("--- Phase 2: NMT fine-tuning ---")
        if args.phase == "nmt" and args.phase != "all":
            # User ran only --phase nmt: use pretrained model from disk if it exists
            if Path(pretrain_dir).exists():
                encoder_path = pretrain_dir
                logger.info("Using existing DAPT checkpoint: %s", encoder_path)
        nmt_path = run_nmt(args, encoder_path, nmt_dir)
    else:
        nmt_path = nmt_dir

    if args.phase in ("align", "all"):
        logger.info("--- Phase 3: Alignment layer ---")
        if args.phase == "align":
            if Path(nmt_dir).exists():
                nmt_path = nmt_dir
                logger.info("Using existing NMT checkpoint: %s", nmt_path)
            else:
                raise SystemExit(
                    f"Error: --phase align requires a trained NMT model at {nmt_dir}. "
                    "Run --phase nmt first."
                )
        run_align(args, nmt_path, align_dir)

    logger.info("Done.  All outputs under: %s", output_root)


if __name__ == "__main__":
    main()
