"""NMT fine-tuning on parallel sentence pairs.

Fine-tunes the EncoderDecoderModel (initialized from DAPT checkpoint) on
the parallel corpus.  The resulting model serves as the backbone for the
dedicated alignment layer training in the next phase.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from bilingual_embeddings.utils.checkpointing import resolve_resume_checkpoint

logger = logging.getLogger(__name__)


@dataclass
class NMTConfig:
    """Hyperparameters and paths for NMT fine-tuning.

    Attributes:
        encoder_path: Path to the DAPT-trained encoder checkpoint (or a raw
            HuggingFace model ID to skip DAPT and start from a pre-trained model).
        output_dir: Directory to save the fine-tuned NMT model.
        corpus_src: Source side of the parallel corpus.
        corpus_tgt: Target side of the parallel corpus.
        use_parallel_for_training: If True, use corpus_src/corpus_tgt (same
            as what will be word-aligned) for NMT training.
        max_src_len: Maximum source sequence length.
        max_tgt_len: Maximum target sequence length.
        num_train_epochs: Number of fine-tuning epochs.
        per_device_train_batch_size: Batch size per GPU/CPU.
        gradient_accumulation_steps: Gradient accumulation steps.
        learning_rate: Peak learning rate.
        warmup_steps: Linear warm-up steps.
        fp16: Use fp16 mixed precision.
        save_steps: Checkpoint interval in steps.
        save_total_limit: Maximum number of checkpoints to keep. None keeps all.
        resume_from_checkpoint: False/None starts fresh, True resumes from the
            latest checkpoint in output_dir, and a string resumes from that
            explicit checkpoint path.
        logging_steps: Logging interval in steps.
        dataloader_num_workers: DataLoader worker processes.
        seed: Random seed.
        shared_vocab: Whether a custom BPE tokenizer was trained in DAPT.
        shared_vocab_size: Vocab size of the custom BPE tokenizer.
    """

    encoder_path: str = "google/muril-base-cased"
    output_dir: str = "models/nmt"

    corpus_src: Optional[str] = None
    corpus_tgt: Optional[str] = None
    use_parallel_for_training: bool = False

    max_src_len: int = 128
    max_tgt_len: int = 128

    num_train_epochs: int = 5
    per_device_train_batch_size: int = 16
    gradient_accumulation_steps: int = 1
    learning_rate: float = 5e-5
    warmup_steps: int = 500
    fp16: bool = True
    save_steps: int = 1_000
    save_total_limit: Optional[int] = 2
    resume_from_checkpoint: bool | str | None = None
    logging_steps: int = 100
    dataloader_num_workers: int = 4
    seed: int = 42

    shared_vocab: bool = False
    shared_vocab_size: int = 40_000

    def validate(self) -> None:
        if not self.corpus_src or not self.corpus_tgt:
            raise ValueError("NMTConfig requires corpus_src and corpus_tgt.")


class NMTTrainer:
    """Fine-tune an EncoderDecoderModel on a parallel corpus.

    Args:
        config: NMTConfig instance.
        tokenizer: HuggingFace tokenizer.  If None, loaded from encoder_path.
        src_lang: Source language code (for logging).
        tgt_lang: Target language code (for logging).
    """

    def __init__(
        self,
        config: NMTConfig,
        tokenizer=None,
        src_lang: str = "src",
        tgt_lang: str = "tgt",
    ) -> None:
        config.validate()
        self.config = config
        self._tokenizer = tokenizer
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def train(self, max_train_samples: int | None = None) -> str:
        """Fine-tune the NMT model.

        Args:
            max_train_samples: Optional cap on training sentence pairs.

        Returns:
            Path to the saved model directory.
        """
        try:
            from transformers import (
                AutoTokenizer,
                Seq2SeqTrainer,
                Seq2SeqTrainingArguments,
            )
        except ImportError:
            raise ImportError("transformers not installed: pip install transformers")

        from bilingual_embeddings.nmt.data import ParallelDataset
        from bilingual_embeddings.nmt.model import build_nmt_model

        cfg = self.config

        # Tokenizer
        tokenizer = self._tokenizer
        if tokenizer is None:
            logger.info("Loading tokenizer from: %s", cfg.encoder_path)
            tokenizer = AutoTokenizer.from_pretrained(cfg.encoder_path)

        # Dataset
        src_file = cfg.corpus_src
        tgt_file = cfg.corpus_tgt

        logger.info(
            "Building parallel dataset: src=%s  tgt=%s", src_file, tgt_file
        )
        dataset = ParallelDataset(
            src_file=src_file,
            tgt_file=tgt_file,
            tokenizer=tokenizer,
            max_src_len=cfg.max_src_len,
            max_tgt_len=cfg.max_tgt_len,
            max_samples=max_train_samples,
        )
        logger.info("Parallel dataset size: %d pairs", len(dataset))

        # Model
        model = build_nmt_model(
            encoder_path=cfg.encoder_path,
            tokenizer=tokenizer,
        )

        # Output dir
        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Training arguments
        training_args = Seq2SeqTrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=cfg.num_train_epochs,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.learning_rate,
            warmup_steps=cfg.warmup_steps,
            fp16=cfg.fp16,
            save_steps=cfg.save_steps,
            logging_steps=cfg.logging_steps,
            save_total_limit=cfg.save_total_limit,
            predict_with_generate=False,
            dataloader_num_workers=cfg.dataloader_num_workers,
            seed=cfg.seed,
            report_to="none",
        )

        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            tokenizer=tokenizer,
        )

        logger.info("Starting NMT fine-tuning ...")
        resume_checkpoint = resolve_resume_checkpoint(
            cfg.resume_from_checkpoint,
            output_dir,
        )
        if cfg.resume_from_checkpoint and not resume_checkpoint:
            logger.warning("Resume requested but no checkpoint found in %s", output_dir)
        if resume_checkpoint:
            logger.info("Resuming NMT fine-tuning from: %s", resume_checkpoint)
        trainer.train(resume_from_checkpoint=resume_checkpoint)

        logger.info("Saving NMT model to %s", output_dir)
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        logger.info("NMT fine-tuning complete.  Model saved to: %s", output_dir)
        return str(output_dir)
