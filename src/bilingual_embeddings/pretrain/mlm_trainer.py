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
    TextListDataset,
)
from bilingual_embeddings.pretrain.distillation import make_distillation_mlm_trainer_class
from bilingual_embeddings.pretrain.lexical_trainer import make_lexical_mlm_trainer_class
from bilingual_embeddings.pretrain.losses import build_lexical_anchor_pairs
from bilingual_embeddings.pretrain.tlm_data import build_tlm_texts, mix_mlm_tlm_texts
from bilingual_embeddings.lexicon.io import read_lexicon
from bilingual_embeddings.utils.checkpointing import resolve_resume_checkpoint
from bilingual_embeddings.vocab.shared_vocab import prepare_tokenizer

logger = logging.getLogger(__name__)

_PLACEHOLDER_LANGS = {"src", "source", "tgt", "target"}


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
        if cfg.objective == "tlm":
            logger.info(
                "Building TLM dataset from parallel corpus: %s / %s",
                cfg.corpus_src,
                cfg.corpus_tgt,
            )
            src_lines = Path(cfg.corpus_src).read_text(encoding="utf-8").splitlines()
            tgt_lines = Path(cfg.corpus_tgt).read_text(encoding="utf-8").splitlines()
            tlm_texts = build_tlm_texts(
                src_lines,
                tgt_lines,
                src_lang=self.src_lang,
                tgt_lang=self.tgt_lang,
                separator=f" {tokenizer.sep_token or '[SEP]'} ",
                max_samples=max_train_samples,
            )
            dataset = TextListDataset(
                tlm_texts,
                tokenizer=tokenizer,
                max_seq_length=cfg.max_seq_length,
            )
        elif cfg.objective in {"mlm_tlm", "mlm_tlm_lexical"}:
            logger.info("Building mixed MLM/TLM dataset")
            if cfg.use_parallel_for_training:
                mlm_src = Path(cfg.corpus_src).read_text(encoding="utf-8").splitlines()
                mlm_tgt = Path(cfg.corpus_tgt).read_text(encoding="utf-8").splitlines()
            else:
                mlm_src = Path(cfg.src_corpus).read_text(encoding="utf-8").splitlines()
                mlm_tgt = Path(cfg.tgt_corpus).read_text(encoding="utf-8").splitlines()
            par_src = Path(cfg.corpus_src).read_text(encoding="utf-8").splitlines()
            par_tgt = Path(cfg.corpus_tgt).read_text(encoding="utf-8").splitlines()
            mlm_texts = [line.strip() for line in (mlm_src + mlm_tgt) if line.strip()]
            tlm_texts = build_tlm_texts(
                par_src,
                par_tgt,
                src_lang=self.src_lang,
                tgt_lang=self.tgt_lang,
                separator=f" {tokenizer.sep_token or '[SEP]'} ",
            )
            mixed = mix_mlm_tlm_texts(
                mlm_texts,
                tlm_texts,
                tlm_probability=cfg.tlm_probability,
            )
            dataset = TextListDataset(
                mixed,
                tokenizer=tokenizer,
                max_seq_length=cfg.max_seq_length,
                max_samples=max_train_samples,
            )
        elif cfg.use_parallel_for_training:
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
        if cfg.distillation_weight > 0.0 and cfg.distillation_loss != "logits_kl":
            model.config.output_hidden_states = True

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

        lexical_anchor_pairs = []
        trainer_class = Trainer
        if cfg.objective == "mlm_tlm_lexical":
            logger.info("Loading lexical anchors from: %s", cfg.lexicon_path)
            lexicon_entries = read_lexicon(cfg.lexicon_path)
            src_filter = None if self.src_lang in _PLACEHOLDER_LANGS else self.src_lang
            tgt_filter = None if self.tgt_lang in _PLACEHOLDER_LANGS else self.tgt_lang
            lexical_anchor_pairs = build_lexical_anchor_pairs(
                lexicon_entries,
                tokenizer,
                src_lang=src_filter,
                tgt_lang=tgt_filter,
            )
            logger.info(
                "Resolved %d lexical token anchor pairs from %d lexicon entries",
                len(lexical_anchor_pairs),
                len(lexicon_entries),
            )
            trainer_class = make_lexical_mlm_trainer_class(Trainer)

        teacher_model = None
        if cfg.distillation_weight > 0.0:
            logger.info("Loading teacher model for distillation: %s", cfg.teacher_model_name)
            teacher_model = AutoModelForMaskedLM.from_pretrained(cfg.teacher_model_name)
            if cfg.distillation_loss != "logits_kl":
                teacher_model.config.output_hidden_states = True
            if cfg.teacher_device:
                teacher_model.to(cfg.teacher_device)
            for parameter in teacher_model.parameters():
                parameter.requires_grad_(False)
            trainer_class = make_distillation_mlm_trainer_class(trainer_class)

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
            save_total_limit=cfg.save_total_limit,
            dataloader_num_workers=cfg.dataloader_num_workers,
            seed=cfg.seed,
            report_to="none",
            no_cuda=False,
        )

        # ------------------------------------------------------------------ #
        # Train                                                                #
        # ------------------------------------------------------------------ #
        trainer_kwargs = {
            "model": model,
            "args": training_args,
            "train_dataset": dataset,
            "data_collator": data_collator,
            "tokenizer": tokenizer,
        }
        if cfg.objective == "mlm_tlm_lexical":
            trainer_kwargs.update(
                {
                    "lexical_anchor_pairs": lexical_anchor_pairs,
                    "lexical_loss_weight": cfg.lexical_loss_weight,
                    "lexical_loss_type": cfg.lexical_loss_type,
                }
            )
        if cfg.distillation_weight > 0.0:
            trainer_kwargs.update(
                {
                    "teacher_model": teacher_model,
                    "distillation_weight": cfg.distillation_weight,
                    "distillation_loss_type": cfg.distillation_loss,
                    "distillation_layers": cfg.distillation_layers,
                    "teacher_device": cfg.teacher_device,
                }
            )
        trainer = trainer_class(**trainer_kwargs)

        logger.info("Starting continued MLM pre-training ...")
        resume_checkpoint = resolve_resume_checkpoint(
            cfg.resume_from_checkpoint,
            output_dir,
        )
        if cfg.resume_from_checkpoint and not resume_checkpoint:
            logger.warning("Resume requested but no checkpoint found in %s", output_dir)
        if resume_checkpoint:
            logger.info("Resuming continued MLM pre-training from: %s", resume_checkpoint)
        trainer.train(resume_from_checkpoint=resume_checkpoint)

        logger.info("Saving model to %s", output_dir)
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        logger.info("DAPT complete.  Model saved to: %s", output_dir)
        return str(output_dir)
