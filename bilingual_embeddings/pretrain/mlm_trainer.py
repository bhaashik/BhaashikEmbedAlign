"""Continued MLM pre-training (Domain-Adaptive Pre-Training / DAPT).

Wraps HuggingFace Trainer to continue masked-language-model training of a
multilingual model (MuRIL, XLM-R, mBERT, …) on language-pair-specific
monolingual data.  The resulting checkpoint is used as the encoder
initialization for downstream NMT fine-tuning.
"""

from __future__ import annotations

import logging
from pathlib import Path

from bilingual_embeddings.pretrain.config import PretrainConfig
from bilingual_embeddings.pretrain.data import (
    MonolingualDataset,
    ParallelToMonolingualDataset,
)
from bilingual_embeddings.vocab.shared_vocab import prepare_tokenizer

logger = logging.getLogger(__name__)


class BilingualMLMTrainer:
    """Continued MLM pre-training on a bilingual monolingual corpus.

    Args:
        config: PretrainConfig instance.
        src_lang: Source language code (for tokenizer verification logging).
        tgt_lang: Target language code (for tokenizer verification logging).
    """

    def __init__(
        self,
        config: PretrainConfig,
        src_lang: str = "src",
        tgt_lang: str = "tgt",
    ) -> None:
        config.validate()
        self.config = config
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang

    def train(self, max_train_samples: int | None = None) -> str:
        """Run continued MLM pre-training.

        Args:
            max_train_samples: Optional cap on training sentences (for smoke
                tests).  Pass None to use the full corpus.

        Returns:
            Path to the directory containing the saved model.
        """
        try:
            from transformers import (
                AutoModelForMaskedLM,
                DataCollatorForLanguageModeling,
                Trainer,
                TrainingArguments,
            )
        except ImportError:
            raise ImportError(
                "transformers not installed: pip install transformers"
            )

        cfg = self.config

        # ------------------------------------------------------------------ #
        # Tokenizer                                                            #
        # ------------------------------------------------------------------ #
        tokenizer = prepare_tokenizer(
            src_lang=self.src_lang,
            tgt_lang=self.tgt_lang,
            model_name=cfg.model_name,
            shared_vocab=cfg.shared_vocab,
            shared_vocab_size=cfg.shared_vocab_size,
            src_corpus=cfg.corpus_src if cfg.use_parallel_for_training else cfg.src_corpus,
            tgt_corpus=cfg.corpus_tgt if cfg.use_parallel_for_training else cfg.tgt_corpus,
            output_dir=cfg.vocab_output_dir,
        )

        # ------------------------------------------------------------------ #
        # Dataset                                                              #
        # ------------------------------------------------------------------ #
        if cfg.use_parallel_for_training:
            logger.info(
                "Building monolingual MLM dataset from parallel corpus: %s / %s",
                cfg.corpus_src,
                cfg.corpus_tgt,
            )
            dataset = ParallelToMonolingualDataset(
                parallel_src=cfg.corpus_src,
                parallel_tgt=cfg.corpus_tgt,
                tokenizer=tokenizer,
                max_seq_length=cfg.max_seq_length,
                max_samples=max_train_samples,
            )
        else:
            logger.info(
                "Building monolingual MLM dataset from separate mono files: %s / %s",
                cfg.src_corpus,
                cfg.tgt_corpus,
            )
            dataset = MonolingualDataset(
                src_corpus=cfg.src_corpus,
                tgt_corpus=cfg.tgt_corpus,
                tokenizer=tokenizer,
                max_seq_length=cfg.max_seq_length,
                max_samples=max_train_samples,
            )

        logger.info("Dataset size: %d examples", len(dataset))

        # ------------------------------------------------------------------ #
        # Model                                                                #
        # ------------------------------------------------------------------ #
        logger.info("Loading base model: %s", cfg.model_name)
        model = AutoModelForMaskedLM.from_pretrained(cfg.model_name)

        if cfg.shared_vocab:
            new_vocab_size = tokenizer.vocab_size
            logger.info(
                "Resizing model embeddings for new vocab size: %d", new_vocab_size
            )
            model.resize_token_embeddings(new_vocab_size)

        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        logger.info("Model parameters: %.1f M", n_params)

        # ------------------------------------------------------------------ #
        # Data collator (dynamic MLM masking)                                 #
        # ------------------------------------------------------------------ #
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=cfg.mlm_probability,
        )

        # ------------------------------------------------------------------ #
        # Training arguments                                                   #
        # ------------------------------------------------------------------ #
        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=cfg.num_train_epochs,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.learning_rate,
            warmup_steps=cfg.warmup_steps,
            fp16=cfg.fp16,
            save_steps=cfg.save_steps,
            logging_steps=cfg.logging_steps,
            save_total_limit=2,
            dataloader_num_workers=cfg.dataloader_num_workers,
            seed=cfg.seed,
            report_to="none",
            no_cuda=False,
        )

        # ------------------------------------------------------------------ #
        # Train                                                                #
        # ------------------------------------------------------------------ #
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            data_collator=data_collator,
            tokenizer=tokenizer,
        )

        logger.info("Starting continued MLM pre-training ...")
        trainer.train()

        logger.info("Saving model to %s", output_dir)
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        logger.info("DAPT complete.  Model saved to: %s", output_dir)
        return str(output_dir)
