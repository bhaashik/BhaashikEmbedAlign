"""Combined NMT + dedicated alignment layer training.

Implements the custom training loop from Song et al. (2020) that adds the
dedicated AlignmentLayer on top of the NMT encoder-decoder and optimizes
the combined loss:

    L = L_word_pred  +  lambda_conc * L_conc

where:
  L_word_pred  — standard NMT cross-entropy (decoder output logits vs labels)
  L_conc       — concentration (negative-entropy) loss on the alignment matrix

The standard HuggingFace Seq2SeqTrainer cannot expose decoder hidden states,
so we write a manual training loop following the pattern in
bilingual_embeddings/adversarial/trainer.py.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from bilingual_embeddings.alignment.concentration_loss import concentration_loss
from bilingual_embeddings.alignment.dedicated_layer import AlignmentLayer
from bilingual_embeddings.alignment.supervision import lexical_alignment_loss
from bilingual_embeddings.lexicon.io import read_lexicon
from bilingual_embeddings.pretrain.losses import build_lexical_anchor_pairs
from bilingual_embeddings.utils.checkpointing import resolve_resume_checkpoint

logger = logging.getLogger(__name__)


@dataclass
class AlignmentTrainerConfig:
    """Hyperparameters for alignment layer training.

    Attributes:
        nmt_model_path: Path to the NMT model saved by NMTTrainer.
        output_dir: Directory to save the trained model + alignment layer.
        corpus_src: Source side of the parallel training corpus.
        corpus_tgt: Target side of the parallel training corpus.
        lambda_conc: Weight on the concentration loss (paper default: 0.1).
        num_train_epochs: Number of fine-tuning epochs.
        per_device_train_batch_size: Batch size per GPU/CPU.
        gradient_accumulation_steps: Gradient accumulation steps.
        learning_rate: Learning rate (applied to both NMT and align layer).
        warmup_steps: Linear warm-up steps.
        fp16: Use fp16 mixed precision.
        max_seq_length: Maximum sequence length for tokenization.
        save_every_n_epochs: Save checkpoint every N epochs.
        save_steps: Save checkpoint every N optimizer steps. Set to 0 to
            disable step checkpointing and rely on epoch checkpoints.
        resume_from_checkpoint: False/None starts fresh, True resumes from the
            latest checkpoint in output_dir, and a string resumes from that
            explicit checkpoint path.
        logging_steps: Log every N optimizer steps.
        dataloader_num_workers: DataLoader worker count.
        seed: Random seed.
        max_train_samples: Cap on training pairs (for smoke tests).
        freeze_nmt: If True, only the alignment layer parameters are updated;
            the NMT encoder-decoder weights are frozen.  Useful when the
            parallel corpus is small.
        lexicon_path: Optional canonical seed lexicon TSV for lexical alignment
            supervision.
        lexical_loss_weight: Weight on lexical alignment supervision. Disabled
            when zero or when lexicon_path is unset.
    """

    nmt_model_path: str = "models/nmt"
    output_dir: str = "models/aligned"

    corpus_src: Optional[str] = None
    corpus_tgt: Optional[str] = None

    lambda_conc: float = 0.1
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-5
    warmup_steps: int = 200
    fp16: bool = True
    max_seq_length: int = 128
    save_every_n_epochs: int = 1
    save_steps: int = 1_000
    resume_from_checkpoint: bool | str | None = None
    logging_steps: int = 50
    dataloader_num_workers: int = 2
    seed: int = 42
    max_train_samples: Optional[int] = None
    freeze_nmt: bool = False
    lexicon_path: Optional[str] = None
    lexical_loss_weight: float = 0.0

    def validate(self) -> None:
        if not self.corpus_src or not self.corpus_tgt:
            raise ValueError(
                "AlignmentTrainerConfig requires corpus_src and corpus_tgt."
            )
        if self.lexical_loss_weight < 0.0:
            raise ValueError("lexical_loss_weight must be >= 0.")
        if self.lexical_loss_weight > 0.0 and not self.lexicon_path:
            raise ValueError("lexical_loss_weight > 0 requires lexicon_path.")


class AlignmentTrainer:
    """Train the NMT encoder-decoder together with the AlignmentLayer.

    Args:
        config: AlignmentTrainerConfig instance.
        tokenizer: HuggingFace tokenizer.  If None, loaded from nmt_model_path.
    """

    def __init__(
        self,
        config: AlignmentTrainerConfig,
        tokenizer=None,
    ) -> None:
        config.validate()
        self.config = config
        self._tokenizer = tokenizer

    def train(self) -> str:
        """Run alignment training.

        Returns:
            Path to the output directory where model checkpoints are saved.
        """
        try:
            from transformers import AutoTokenizer, EncoderDecoderModel, get_linear_schedule_with_warmup
        except ImportError:
            raise ImportError("transformers not installed: pip install transformers")

        from bilingual_embeddings.nmt.data import ParallelDataset

        cfg = self.config
        torch.manual_seed(cfg.seed)

        # ------------------------------------------------------------------ #
        # Device                                                               #
        # ------------------------------------------------------------------ #
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        logger.info("Training on device: %s", device)

        # ------------------------------------------------------------------ #
        # Tokenizer                                                            #
        # ------------------------------------------------------------------ #
        tokenizer = self._tokenizer
        if tokenizer is None:
            logger.info("Loading tokenizer from: %s", cfg.nmt_model_path)
            tokenizer = AutoTokenizer.from_pretrained(cfg.nmt_model_path)

        # ------------------------------------------------------------------ #
        # Dataset & DataLoader                                                 #
        # ------------------------------------------------------------------ #
        dataset = ParallelDataset(
            src_file=cfg.corpus_src,
            tgt_file=cfg.corpus_tgt,
            tokenizer=tokenizer,
            max_src_len=cfg.max_seq_length,
            max_tgt_len=cfg.max_seq_length,
            max_samples=cfg.max_train_samples,
        )
        loader = DataLoader(
            dataset,
            batch_size=cfg.per_device_train_batch_size,
            shuffle=True,
            num_workers=cfg.dataloader_num_workers,
            pin_memory=device.type == "cuda",
        )
        logger.info("Training pairs: %d", len(dataset))

        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        resume_checkpoint = resolve_resume_checkpoint(
            cfg.resume_from_checkpoint,
            out_dir,
        )

        lexical_anchor_pairs = []
        if cfg.lexical_loss_weight > 0.0:
            logger.info("Loading lexical alignment supervision from: %s", cfg.lexicon_path)
            lexicon_entries = read_lexicon(cfg.lexicon_path)
            lexical_anchor_pairs = build_lexical_anchor_pairs(
                lexicon_entries,
                tokenizer,
            )
            logger.info(
                "Resolved %d lexical alignment token pairs from %d lexicon entries",
                len(lexical_anchor_pairs),
                len(lexicon_entries),
            )

        # ------------------------------------------------------------------ #
        # NMT model                                                            #
        # ------------------------------------------------------------------ #
        nmt_load_path = resume_checkpoint or cfg.nmt_model_path
        logger.info("Loading NMT model from: %s", nmt_load_path)
        nmt_model = EncoderDecoderModel.from_pretrained(nmt_load_path)
        nmt_model = nmt_model.to(device)
        nmt_model.train()

        if cfg.freeze_nmt:
            for p in nmt_model.parameters():
                p.requires_grad = False
            logger.info("NMT parameters frozen; only AlignmentLayer will be trained.")

        # ------------------------------------------------------------------ #
        # Alignment layer                                                      #
        # ------------------------------------------------------------------ #
        d_model = nmt_model.config.encoder.hidden_size
        src_vocab_size = tokenizer.vocab_size

        align_layer = AlignmentLayer(d_model=d_model, src_vocab_size=src_vocab_size)
        # Initialize output projection from pre-trained embeddings
        align_layer.init_output_from_embeddings(
            nmt_model.encoder.embeddings.word_embeddings.weight.data
        )
        align_layer = align_layer.to(device)
        align_layer.train()

        # ------------------------------------------------------------------ #
        # Optimizer & scheduler                                                #
        # ------------------------------------------------------------------ #
        trainable_params = list(align_layer.parameters())
        if not cfg.freeze_nmt:
            trainable_params += list(nmt_model.parameters())

        optimizer = torch.optim.AdamW(trainable_params, lr=cfg.learning_rate)

        total_steps = (len(loader) // cfg.gradient_accumulation_steps) * cfg.num_train_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=cfg.warmup_steps,
            num_training_steps=total_steps,
        )

        # ------------------------------------------------------------------ #
        # fp16 scaler                                                          #
        # ------------------------------------------------------------------ #
        scaler = None
        if cfg.fp16 and device.type == "cuda":
            scaler = torch.cuda.amp.GradScaler()

        # ------------------------------------------------------------------ #
        # Training loop                                                        #
        # ------------------------------------------------------------------ #
        ce_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
        global_step = 0
        start_epoch = 1
        skip_batches = 0
        total_loss_acc = 0.0
        nmt_loss_acc = 0.0
        conc_loss_acc = 0.0
        lexical_loss_acc = 0.0

        if cfg.resume_from_checkpoint and not resume_checkpoint:
            logger.warning("Resume requested but no checkpoint found in %s", out_dir)
        if resume_checkpoint:
            state = self._load_checkpoint(
                Path(resume_checkpoint),
                nmt_model,
                align_layer,
                optimizer,
                scheduler,
                scaler,
                device,
            )
            global_step = int(state.get("global_step", 0))
            start_epoch = int(state.get("epoch", 0)) + 1
            if not state.get("epoch_complete", True):
                start_epoch = int(state.get("epoch", 1))
                skip_batches = int(state.get("batch_in_epoch", 0))
            logger.info(
                "Resuming alignment training from %s at epoch=%d global_step=%d",
                resume_checkpoint,
                start_epoch,
                global_step,
            )

        for epoch in range(start_epoch, cfg.num_train_epochs + 1):
            logger.info("=== Epoch %d / %d ===", epoch, cfg.num_train_epochs)
            loop = tqdm(loader, desc=f"Epoch {epoch}", leave=False)

            for step, batch in enumerate(loop):
                if epoch == start_epoch and step < skip_batches:
                    continue
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                # Decoder inputs: shift labels right (teacher forcing)
                # Replace -100 padding labels with pad_token_id for decoder input
                dec_input_ids = _shift_right(labels, tokenizer.pad_token_id or 0)

                with torch.cuda.amp.autocast(enabled=(scaler is not None)):
                    # -------------------------------------------------- #
                    # NMT forward pass with hidden states                  #
                    # -------------------------------------------------- #
                    enc_out = nmt_model.encoder(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=True,
                    )
                    enc_hidden = enc_out.last_hidden_state   # (B, S, d)

                    # Source embeddings for alignment layer context
                    src_emb = nmt_model.encoder.embeddings.word_embeddings(input_ids)  # (B, S, d)

                    # Decoder attention mask for decoder inputs
                    dec_mask = (dec_input_ids != (tokenizer.pad_token_id or 0)).long()

                    dec_out = nmt_model.decoder(
                        input_ids=dec_input_ids,
                        attention_mask=dec_mask,
                        encoder_hidden_states=enc_hidden,
                        encoder_attention_mask=attention_mask,
                        output_hidden_states=True,
                    )
                    dec_hidden = dec_out.hidden_states[-1]  # (B, T, d)

                    # NMT word prediction loss via LM head
                    lm_logits = nmt_model.decoder.cls(dec_hidden)  # (B, T, vocab)
                    nmt_loss = ce_loss_fn(
                        lm_logits.reshape(-1, lm_logits.size(-1)),
                        labels.reshape(-1),
                    )

                    # -------------------------------------------------- #
                    # Alignment layer forward pass                          #
                    # -------------------------------------------------- #
                    # Padding mask: True where src tokens are pad
                    src_pad_mask = (input_ids == (tokenizer.pad_token_id or 0))
                    tgt_pad_mask = (dec_input_ids == (tokenizer.pad_token_id or 0))

                    alpha, _word_logits = align_layer(
                        decoder_hidden=dec_hidden,
                        encoder_hidden=enc_hidden,
                        src_embeddings=src_emb,
                        src_key_padding_mask=src_pad_mask,
                    )

                    conc = concentration_loss(alpha, padding_mask=tgt_pad_mask)
                    lex_loss = lexical_alignment_loss(
                        alpha,
                        source_token_ids=input_ids,
                        target_token_ids=dec_input_ids,
                        anchor_pairs=lexical_anchor_pairs,
                        source_padding_mask=src_pad_mask,
                        target_padding_mask=tgt_pad_mask,
                    )

                    # -------------------------------------------------- #
                    # Combined loss                                         #
                    # -------------------------------------------------- #
                    loss = (
                        nmt_loss
                        + cfg.lambda_conc * conc
                        + cfg.lexical_loss_weight * lex_loss
                    )
                    loss = loss / cfg.gradient_accumulation_steps

                # Backward
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                total_loss_acc += loss.item() * cfg.gradient_accumulation_steps
                nmt_loss_acc += nmt_loss.item()
                conc_loss_acc += conc.item()
                lexical_loss_acc += lex_loss.item()

                # Optimizer step every gradient_accumulation_steps
                if (step + 1) % cfg.gradient_accumulation_steps == 0:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    if cfg.save_steps and global_step % cfg.save_steps == 0:
                        self._save_checkpoint(
                            out_dir / f"checkpoint-step{global_step}",
                            nmt_model,
                            align_layer,
                            tokenizer,
                            d_model,
                            src_vocab_size,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            scaler=scaler,
                            epoch=epoch,
                            global_step=global_step,
                            batch_in_epoch=step + 1,
                            epoch_complete=False,
                        )

                    if global_step % cfg.logging_steps == 0:
                        n = cfg.logging_steps * cfg.gradient_accumulation_steps
                        logger.info(
                            "Step %d | loss=%.4f  nmt=%.4f  conc=%.4f  lexical=%.4f",
                            global_step,
                            total_loss_acc / n,
                            nmt_loss_acc / n,
                            conc_loss_acc / n,
                            lexical_loss_acc / n,
                        )
                        total_loss_acc = 0.0
                        nmt_loss_acc = 0.0
                        conc_loss_acc = 0.0
                        lexical_loss_acc = 0.0

                loop.set_postfix(
                    loss=f"{loss.item() * cfg.gradient_accumulation_steps:.4f}"
                )

            # Epoch checkpoint
            if epoch % cfg.save_every_n_epochs == 0:
                self._save_checkpoint(
                    out_dir / f"checkpoint-epoch{epoch}",
                    nmt_model,
                    align_layer,
                    tokenizer,
                    d_model,
                    src_vocab_size,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    global_step=global_step,
                    batch_in_epoch=len(loader),
                    epoch_complete=True,
                )

        # Final save
        final_dir = out_dir / "final"
        self._save_checkpoint(
            final_dir,
            nmt_model,
            align_layer,
            tokenizer,
            d_model,
            src_vocab_size,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=cfg.num_train_epochs,
            global_step=global_step,
            batch_in_epoch=len(loader),
            epoch_complete=True,
        )
        logger.info("Alignment training complete.  Model saved to: %s", final_dir)
        return str(final_dir)

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _save_checkpoint(
        save_dir: Path,
        nmt_model,
        align_layer: AlignmentLayer,
        tokenizer,
        d_model: int,
        src_vocab_size: int,
        optimizer=None,
        scheduler=None,
        scaler=None,
        epoch: int = 0,
        global_step: int = 0,
        batch_in_epoch: int = 0,
        epoch_complete: bool = True,
    ) -> None:
        save_dir.mkdir(parents=True, exist_ok=True)
        # Save NMT model
        nmt_model.save_pretrained(str(save_dir))
        tokenizer.save_pretrained(str(save_dir))
        # Save alignment layer
        layer_path = save_dir / "alignment_layer.pt"
        torch.save(align_layer.state_dict(), str(layer_path))
        # Save metadata for loading
        meta = {
            "d_model": d_model,
            "src_vocab_size": src_vocab_size,
            "epoch": epoch,
            "global_step": global_step,
            "batch_in_epoch": batch_in_epoch,
            "epoch_complete": epoch_complete,
        }
        (save_dir / "alignment_layer.json").write_text(json.dumps(meta, indent=2))
        training_state = {
            "epoch": epoch,
            "global_step": global_step,
            "batch_in_epoch": batch_in_epoch,
            "epoch_complete": epoch_complete,
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
        }
        torch.save(training_state, str(save_dir / "trainer_state.pt"))
        logger.info("Checkpoint saved to %s", save_dir)

    @staticmethod
    def _load_checkpoint(
        checkpoint_dir: Path,
        nmt_model,
        align_layer: AlignmentLayer,
        optimizer,
        scheduler,
        scaler,
        device,
    ) -> dict:
        layer_path = checkpoint_dir / "alignment_layer.pt"
        if not layer_path.exists():
            raise FileNotFoundError(f"Missing alignment layer checkpoint: {layer_path}")
        align_layer.load_state_dict(torch.load(str(layer_path), map_location=device))

        state_path = checkpoint_dir / "trainer_state.pt"
        if not state_path.exists():
            meta_path = checkpoint_dir / "alignment_layer.json"
            if meta_path.exists():
                return json.loads(meta_path.read_text(encoding="utf-8"))
            return {}

        state = torch.load(str(state_path), map_location=device)
        if state.get("optimizer") is not None:
            optimizer.load_state_dict(state["optimizer"])
        if state.get("scheduler") is not None:
            scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        return state


# ---------------------------------------------------------------------------
# Helper: shift decoder input ids right
# ---------------------------------------------------------------------------


def _shift_right(labels: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Shift label tensor right by one position for teacher forcing.

    The first decoder input is the pad token (acting as the BOS/CLS token).
    Positions where labels == -100 (padding) are replaced with pad_id.
    """
    shifted = labels.new_zeros(labels.shape)
    shifted[:, 1:] = labels[:, :-1].clone()
    shifted[:, 0] = pad_id
    # Replace -100 (label padding) with pad_id
    shifted[shifted == -100] = pad_id
    return shifted
