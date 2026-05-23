"""Joint bilingual embedding training (Option 2 / Zhang et al. style).

Trains a single encoder on three weighted data streams simultaneously:

* **Source MLM** — masked language modeling on monolingual source text.
* **Target MLM** — masked language modeling on monolingual target text.
* **Cross-lingual alignment** — either TLM (concatenated src+tgt masked pairs)
  or contrastive NT-Xent on CLS embeddings of parallel sentence pairs.

Optionally adds lexical anchor supervision (Pharaoh-format word alignment file
or a seed lexicon TSV), reusing the existing
``bilingual_embeddings.alignment.supervision.lexical_alignment_loss`` logic
at the hidden-state level.

This is architecturally distinct from Song et al. (2020):

* No sequential DAPT → NMT → AlignmentLayer phases.
* No NMT encoder-decoder — a single encoder only.
* All objectives are optimized jointly in one training loop.
* Better suited when the goal is high-quality bilingual representations rather
  than a dedicated word-alignment layer.

The trainer can be initialized from any HuggingFace masked-LM checkpoint,
including the output of :class:`~bilingual_embeddings.pretrain.model_merger.ModelMerger`.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional

logger = logging.getLogger(__name__)

AlignmentLoss = Literal["tlm", "contrastive"]


@dataclass
class JointBilingualConfig:
    """Hyperparameters for joint bilingual MLM + alignment training.

    Attributes:
        model_name: HuggingFace model to start from.  Can be the output
            directory of :class:`ModelMerger`.
        output_dir: Where to save the trained model.
        src_corpus: Monolingual source corpus (one sentence per line).
        tgt_corpus: Monolingual target corpus (one sentence per line).
        parallel_src: Source side of the parallel corpus.
        parallel_tgt: Target side of the parallel corpus.
        pharaoh_file: Optional Pharaoh word-alignment file for the parallel
            corpus.  Enables word-alignment supervision loss.
        src_mlm_weight: Loss weight for source MLM stream.
        tgt_mlm_weight: Loss weight for target MLM stream.
        alignment_weight: Loss weight for cross-lingual alignment stream.
        word_align_weight: Loss weight for Pharaoh-supervised alignment.
            Only used when ``pharaoh_file`` is set.
        alignment_loss: ``"tlm"`` concatenates src+tgt with [SEP] and applies
            standard MLM masking.  ``"contrastive"`` minimizes NT-Xent between
            CLS embeddings of parallel pairs.
        contrastive_temperature: Softmax temperature for NT-Xent (default 0.07).
        src_lang: Source language code (for normalization).
        tgt_lang: Target language code (for normalization).
        mlm_probability: Token masking probability.
        max_seq_length: Maximum tokenized length.
        num_train_epochs: Training epochs.
        per_device_train_batch_size: Batch size per device.
        gradient_accumulation_steps: Gradient accumulation steps.
        learning_rate: Peak Adam learning rate.
        warmup_steps: Linear warm-up steps.
        fp16: Mixed-precision training (requires CUDA).
        save_steps: Save a checkpoint every N optimizer steps.
        save_total_limit: Maximum checkpoints to retain.
        logging_steps: Log every N steps.
        seed: Random seed.
    """

    model_name: str = "google/muril-base-cased"
    output_dir: str = "models/joint_bilingual"

    src_corpus: Optional[str] = None
    tgt_corpus: Optional[str] = None
    parallel_src: Optional[str] = None
    parallel_tgt: Optional[str] = None
    pharaoh_file: Optional[str] = None

    src_mlm_weight: float = 0.33
    tgt_mlm_weight: float = 0.33
    alignment_weight: float = 0.34
    word_align_weight: float = 0.1

    alignment_loss: AlignmentLoss = "tlm"
    contrastive_temperature: float = 0.07

    src_lang: str = "src"
    tgt_lang: str = "tgt"

    mlm_probability: float = 0.15
    max_seq_length: int = 128
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-5
    warmup_steps: int = 500
    fp16: bool = True
    save_steps: int = 1_000
    save_total_limit: Optional[int] = 2
    resume_from_checkpoint: bool | str | None = None
    logging_steps: int = 100
    dataloader_num_workers: int = 4
    seed: int = 42

    def validate(self) -> None:
        if not self.model_name:
            raise ValueError("model_name is required")
        if not self.output_dir:
            raise ValueError("output_dir is required")
        if self.alignment_loss not in {"tlm", "contrastive"}:
            raise ValueError(f"Unknown alignment_loss: {self.alignment_loss!r}")
        if not (0.0 <= self.contrastive_temperature):
            raise ValueError("contrastive_temperature must be > 0")
        weights = self.src_mlm_weight + self.tgt_mlm_weight + self.alignment_weight
        if weights <= 0:
            raise ValueError("Sum of loss weights must be > 0")
        if self.parallel_src or self.parallel_tgt:
            if not (self.parallel_src and self.parallel_tgt):
                raise ValueError("Both parallel_src and parallel_tgt are required together")
        else:
            if self.alignment_loss == "contrastive" or self.alignment_weight > 0:
                raise ValueError(
                    "alignment_weight > 0 requires parallel_src and parallel_tgt"
                )
        if self.pharaoh_file and not self.parallel_src:
            raise ValueError("pharaoh_file requires parallel_src and parallel_tgt")
        if self.word_align_weight > 0 and not self.pharaoh_file:
            raise ValueError("word_align_weight > 0 requires pharaoh_file")


def contrastive_alignment_loss(src_cls, tgt_cls, temperature: float = 0.07):
    """NT-Xent (symmetric InfoNCE) loss between CLS embeddings of parallel pairs.

    Args:
        src_cls: Tensor of shape ``(batch, hidden_dim)`` — source CLS vectors.
        tgt_cls: Tensor of shape ``(batch, hidden_dim)`` — target CLS vectors.
        temperature: Softmax temperature (lower = sharper).

    Returns:
        Scalar loss tensor.
    """
    import torch
    import torch.nn.functional as F

    src_norm = F.normalize(src_cls, dim=-1)
    tgt_norm = F.normalize(tgt_cls, dim=-1)
    sim = torch.matmul(src_norm, tgt_norm.T) / temperature
    labels = torch.arange(sim.size(0), device=sim.device)
    loss = (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels)) / 2
    return loss


def _read_pharaoh_pairs(path: str) -> List[List[tuple[int, int]]]:
    """Parse a Pharaoh alignment file into a list of (src_pos, tgt_pos) lists."""
    result = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        pairs = []
        for token in line.strip().split():
            if "-" in token:
                parts = token.split("-")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    pairs.append((int(parts[0]), int(parts[1])))
        result.append(pairs)
    return result


class JointBilingualTrainer:
    """Joint bilingual MLM + alignment trainer.

    Args:
        config: :class:`JointBilingualConfig` instance.
        src_lang: Source language code override (default: config.src_lang).
        tgt_lang: Target language code override (default: config.tgt_lang).
    """

    def __init__(
        self,
        config: JointBilingualConfig,
        src_lang: Optional[str] = None,
        tgt_lang: Optional[str] = None,
    ) -> None:
        config.validate()
        self.config = config
        self.src_lang = src_lang or config.src_lang
        self.tgt_lang = tgt_lang or config.tgt_lang

    def train(self, max_train_samples: Optional[int] = None) -> str:
        """Run joint bilingual training.

        Args:
            max_train_samples: Optional per-stream sentence cap for smoke tests.

        Returns:
            Path to the saved model directory.
        """
        try:
            import torch
            from transformers import (
                AutoModelForMaskedLM,
                AutoTokenizer,
                DataCollatorForLanguageModeling,
                get_linear_schedule_with_warmup,
            )
        except ImportError:
            raise ImportError("transformers and torch required: pip install transformers torch")

        try:
            from torch.cuda.amp import GradScaler, autocast
            _amp_available = True
        except ImportError:
            _amp_available = False

        cfg = self.config
        random.seed(cfg.seed)

        try:
            import torch
            torch.manual_seed(cfg.seed)
        except Exception:
            pass

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_fp16 = cfg.fp16 and device.type == "cuda" and _amp_available

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        model = AutoModelForMaskedLM.from_pretrained(cfg.model_name).to(device)
        collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=cfg.mlm_probability,
        )

        src_texts = self._load_mono(cfg.src_corpus, "source", max_train_samples)
        tgt_texts = self._load_mono(cfg.tgt_corpus, "target", max_train_samples)
        par_src, par_tgt = self._load_parallel(max_train_samples)
        pharaoh = _read_pharaoh_pairs(cfg.pharaoh_file) if cfg.pharaoh_file else []
        if pharaoh and len(pharaoh) < len(par_src):
            pharaoh += [[]] * (len(par_src) - len(pharaoh))

        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        total_steps = (
            max(len(src_texts), len(tgt_texts), max(len(par_src), 1))
            // cfg.per_device_train_batch_size
            // cfg.gradient_accumulation_steps
            * cfg.num_train_epochs
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=cfg.warmup_steps, num_training_steps=max(total_steps, 1)
        )
        scaler = GradScaler() if use_fp16 else None

        output_path = Path(cfg.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        global_step = 0
        for epoch in range(cfg.num_train_epochs):
            model.train()
            epoch_loss = 0.0
            n_updates = 0
            optimizer.zero_grad()

            batches = list(self._stream_batches(
                src_texts, tgt_texts, par_src, par_tgt, pharaoh,
                tokenizer, collator,
            ))
            random.shuffle(batches)

            for step_idx, (stream, batch) in enumerate(batches):
                with (autocast() if use_fp16 else _nullctx()):
                    loss = self._compute_loss(model, batch, stream, tokenizer, device)
                    loss = loss / cfg.gradient_accumulation_steps

                if scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                if (step_idx + 1) % cfg.gradient_accumulation_steps == 0:
                    if scaler:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1
                    n_updates += 1
                    epoch_loss += loss.item() * cfg.gradient_accumulation_steps

                    if cfg.logging_steps and global_step % cfg.logging_steps == 0:
                        avg = epoch_loss / n_updates
                        logger.info("[step %d] %s loss=%.4f", global_step, stream, avg)

                    if cfg.save_steps and global_step % cfg.save_steps == 0:
                        ckpt = output_path / f"checkpoint-{global_step}"
                        ckpt.mkdir(exist_ok=True)
                        model.save_pretrained(str(ckpt))
                        tokenizer.save_pretrained(str(ckpt))

            logger.info("Epoch %d/%d done — avg loss %.4f", epoch + 1, cfg.num_train_epochs,
                        epoch_loss / max(n_updates, 1))

        tokenizer.save_pretrained(str(output_path))
        model.save_pretrained(str(output_path))
        logger.info("Saved joint bilingual model to %s", output_path)
        return str(output_path.resolve())

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _load_mono(self, path: Optional[str], label: str,
                   cap: Optional[int]) -> List[str]:
        if not path:
            return []
        lines = [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        if cap:
            lines = lines[:cap]
        logger.info("Loaded %d %s mono sentences from %s", len(lines), label, path)
        return lines

    def _load_parallel(self, cap: Optional[int]):
        cfg = self.config
        if not cfg.parallel_src:
            return [], []
        src = [l.strip() for l in Path(cfg.parallel_src).read_text(encoding="utf-8").splitlines() if l.strip()]
        tgt = [l.strip() for l in Path(cfg.parallel_tgt).read_text(encoding="utf-8").splitlines() if l.strip()]
        n = min(len(src), len(tgt))
        src, tgt = src[:n], tgt[:n]
        if cap:
            src, tgt = src[:cap], tgt[:cap]
        logger.info("Loaded %d parallel pairs", len(src))
        return src, tgt

    def _tokenize_batch(self, texts: List[str], tokenizer, max_length: int):
        import torch
        enc = tokenizer(
            texts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return enc

    def _stream_batches(self, src_texts, tgt_texts, par_src, par_tgt, pharaoh,
                        tokenizer, collator):
        """Yield (stream_name, batch) tuples from all three data streams."""
        import torch

        cfg = self.config
        bs = cfg.per_device_train_batch_size

        def mono_batches(texts, label, weight):
            if not texts or weight <= 0:
                return
            for i in range(0, len(texts), bs):
                chunk = texts[i: i + bs]
                if not chunk:
                    continue
                enc = tokenizer(
                    chunk, max_length=cfg.max_seq_length,
                    padding="max_length", truncation=True,
                )
                batch = collator([{k: v[j] for k, v in enc.items()}
                                  for j in range(len(chunk))])
                yield label, batch

        yield from mono_batches(src_texts, "src_mlm", cfg.src_mlm_weight)
        yield from mono_batches(tgt_texts, "tgt_mlm", cfg.tgt_mlm_weight)

        if par_src and cfg.alignment_weight > 0:
            if cfg.alignment_loss == "tlm":
                tlm_texts = [f"{s} [SEP] {t}" for s, t in zip(par_src, par_tgt)]
                yield from mono_batches(tlm_texts, "tlm", cfg.alignment_weight)
            else:
                for i in range(0, len(par_src), bs):
                    src_chunk = par_src[i: i + bs]
                    tgt_chunk = par_tgt[i: i + bs]
                    if not src_chunk:
                        continue
                    pa_batch = pharaoh[i: i + bs] if pharaoh else []
                    yield "contrastive", {
                        "src_texts": src_chunk,
                        "tgt_texts": tgt_chunk,
                        "pharaoh": pa_batch,
                    }

    def _compute_loss(self, model, batch, stream: str, tokenizer, device):
        import torch

        cfg = self.config

        if stream in ("src_mlm", "tgt_mlm", "tlm"):
            b = {k: v.to(device) for k, v in batch.items()}
            out = model(**b)
            w = cfg.src_mlm_weight if stream == "src_mlm" else (
                cfg.tgt_mlm_weight if stream == "tgt_mlm" else cfg.alignment_weight
            )
            return out.loss * w

        if stream == "contrastive":
            src_enc = tokenizer(
                batch["src_texts"], max_length=cfg.max_seq_length,
                padding=True, truncation=True, return_tensors="pt",
            )
            tgt_enc = tokenizer(
                batch["tgt_texts"], max_length=cfg.max_seq_length,
                padding=True, truncation=True, return_tensors="pt",
            )
            src_out = model(**{k: v.to(device) for k, v in src_enc.items()},
                            output_hidden_states=True)
            tgt_out = model(**{k: v.to(device) for k, v in tgt_enc.items()},
                            output_hidden_states=True)
            src_cls = src_out.hidden_states[-1][:, 0, :]
            tgt_cls = tgt_out.hidden_states[-1][:, 0, :]
            c_loss = contrastive_alignment_loss(src_cls, tgt_cls, cfg.contrastive_temperature)
            loss = c_loss * cfg.alignment_weight

            if cfg.word_align_weight > 0 and batch.get("pharaoh"):
                wa_loss = self._word_align_loss(
                    model, src_enc, tgt_enc, batch["pharaoh"], tokenizer, device
                )
                loss = loss + wa_loss * cfg.word_align_weight

            return loss

        raise ValueError(f"Unknown stream: {stream!r}")

    def _word_align_loss(self, model, src_enc, tgt_enc, pharaoh_batch, tokenizer, device):
        """Soft word alignment supervision using attention from the last layer."""
        import torch
        import torch.nn.functional as F

        src_out = model(**{k: v.to(device) for k, v in src_enc.items()},
                        output_attentions=True)
        alpha = src_out.attentions[-1].mean(dim=1)  # (batch, src_len, src_len)

        losses = []
        for b_idx, pairs in enumerate(pharaoh_batch):
            for src_pos, tgt_pos in pairs:
                if src_pos >= alpha.size(2) or tgt_pos >= alpha.size(1):
                    continue
                losses.append(-torch.log(alpha[b_idx, tgt_pos, src_pos] + 1e-8))

        return torch.stack(losses).mean() if losses else torch.zeros((), device=device)


class _nullctx:
    """No-op context manager (replaces autocast when fp16 unavailable)."""
    def __enter__(self): return self
    def __exit__(self, *a): pass
