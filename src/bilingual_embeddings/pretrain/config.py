"""Configuration dataclass for continued MLM pre-training (DAPT)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Optional

PretrainObjective = Literal["mlm", "tlm", "mlm_tlm", "mlm_tlm_lexical"]
LexicalLossType = Literal["cosine", "mse"]
DistillationLossType = Literal["hidden_mse", "hidden_cosine", "logits_kl"]


@dataclass
class PretrainConfig:
    """Hyperparameters and paths for Domain-Adaptive Pre-Training (DAPT).

    The training procedure continues MLM pre-training of a multilingual
    transformer (e.g. MuRIL) on the monolingual sides of a language-pair
    corpus, producing a model that is more sensitive to the specific
    vocabulary and grammar of the target language pair.

    Attributes:
        model_name: HuggingFace model identifier to start from.
        output_dir: Directory where the fine-tuned model is saved.
        src_corpus: Path to the source-language monolingual corpus
            (one sentence per line).  Used when use_parallel_for_training=False.
        tgt_corpus: Path to the target-language monolingual corpus.
            Used when use_parallel_for_training=False.
        corpus_src: Path to the source side of the parallel corpus.
            Used when use_parallel_for_training=True.
        corpus_tgt: Path to the target side of the parallel corpus.
            Used when use_parallel_for_training=True.
        use_parallel_for_training: If True, extract monolingual sides from
            the parallel corpus instead of loading separate mono files.
        shared_vocab: If True, train a new BPE tokenizer on combined data.
            If False (default), reuse the base model's tokenizer.
        shared_vocab_size: Vocabulary size for new BPE tokenizer.
        vocab_output_dir: Where to save the trained SentencePiece model
            (required when shared_vocab=True).
        mlm_probability: Fraction of tokens to mask during MLM.
        max_seq_length: Maximum tokenized sequence length.
        num_train_epochs: Number of training epochs.
        per_device_train_batch_size: Batch size per GPU/CPU.
        gradient_accumulation_steps: Steps before an optimizer update.
        learning_rate: Peak learning rate.
        warmup_steps: Number of linear warm-up steps.
        fp16: Use 16-bit floating-point training (requires CUDA).
        save_steps: Checkpoint every N steps.
        save_total_limit: Maximum number of checkpoints to keep. None keeps all.
        resume_from_checkpoint: False/None starts fresh, True resumes from the
            latest checkpoint in output_dir, and a string resumes from that
            explicit checkpoint path.
        logging_steps: Log every N steps.
        dataloader_num_workers: Number of DataLoader worker processes.
        seed: Random seed for reproducibility.
        objective: Continued-pretraining objective. ``mlm`` preserves the
            legacy DAPT behavior. ``tlm`` builds translation-language-modeling
            examples from parallel lines. ``mlm_tlm`` combines both streams.
            ``mlm_tlm_lexical`` adds lexical anchor loss to mixed MLM/TLM.
        tlm_probability: Fraction of examples drawn from TLM when
            objective="mlm_tlm". Values are interpreted by deterministic
            dataset construction, not by random sampling.
        lexicon_path: Optional seed lexicon for later lexical-loss training.
        lexical_loss_weight: Weight for lexical anchor loss when the lexical
            objective is enabled.
        lexical_loss_type: Lexical anchor loss type.
        teacher_model_name: Optional Hugging Face teacher model. Distillation
            is disabled when this is unset or distillation_weight is zero.
        distillation_weight: Weight for the teacher distillation loss.
        distillation_layers: Student/teacher hidden-state layer indices to
            compare. Empty means use the final hidden layer.
        distillation_loss: Distillation loss type.
        teacher_device: Optional device override for the teacher model.
    """

    # Model
    model_name: str = "google/muril-base-cased"
    output_dir: str = "models/pretrain"

    # Data — separate monolingual files (use_parallel_for_training=False)
    src_corpus: Optional[str] = None
    tgt_corpus: Optional[str] = None

    # Data — parallel corpus as source (use_parallel_for_training=True)
    corpus_src: Optional[str] = None
    corpus_tgt: Optional[str] = None
    use_parallel_for_training: bool = False

    # Objective selection
    objective: PretrainObjective = "mlm"
    tlm_probability: float = 0.5
    lexicon_path: Optional[str] = None
    lexical_loss_weight: float = 0.1
    lexical_loss_type: LexicalLossType = "cosine"

    # Optional teacher distillation
    teacher_model_name: Optional[str] = None
    distillation_weight: float = 0.0
    distillation_layers: List[int] = field(default_factory=list)
    distillation_loss: DistillationLossType = "hidden_mse"
    teacher_device: Optional[str] = None

    # Shared vocabulary
    shared_vocab: bool = False
    shared_vocab_size: int = 40_000
    vocab_output_dir: Optional[str] = None

    # MLM hyperparameters
    mlm_probability: float = 0.15
    max_seq_length: int = 128

    # Training hyperparameters
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 32
    gradient_accumulation_steps: int = 1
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
        """Raise ValueError if required fields are missing."""
        if self.objective not in {"mlm", "tlm", "mlm_tlm", "mlm_tlm_lexical"}:
            raise ValueError(f"Unknown pretraining objective: {self.objective!r}")
        if not 0.0 <= self.tlm_probability <= 1.0:
            raise ValueError("tlm_probability must be in [0, 1].")
        if self.lexical_loss_weight < 0.0:
            raise ValueError("lexical_loss_weight must be >= 0.")
        if self.lexical_loss_type not in {"cosine", "mse"}:
            raise ValueError(f"Unknown lexical_loss_type: {self.lexical_loss_type!r}")
        if self.distillation_weight < 0.0:
            raise ValueError("distillation_weight must be >= 0.")
        if self.distillation_weight > 0.0 and not self.teacher_model_name:
            raise ValueError("distillation_weight > 0 requires teacher_model_name.")
        if self.distillation_loss not in {"hidden_mse", "hidden_cosine", "logits_kl"}:
            raise ValueError(f"Unknown distillation_loss: {self.distillation_loss!r}")

        requires_parallel = self.objective in {"tlm", "mlm_tlm", "mlm_tlm_lexical"}

        if self.use_parallel_for_training or requires_parallel:
            if not self.corpus_src or not self.corpus_tgt:
                raise ValueError(
                    "Parallel objectives require corpus_src and corpus_tgt."
                )

        requires_mlm_mono = self.objective in {"mlm", "mlm_tlm", "mlm_tlm_lexical"}
        if not self.use_parallel_for_training and requires_mlm_mono:
            if not self.src_corpus or not self.tgt_corpus:
                raise ValueError(
                    "MLM objectives with use_parallel_for_training=False require "
                    "src_corpus and tgt_corpus."
                )
        if self.objective == "mlm_tlm_lexical" and not self.lexicon_path:
            raise ValueError("objective='mlm_tlm_lexical' requires lexicon_path.")
        if self.shared_vocab:
            if not self.vocab_output_dir:
                raise ValueError(
                    "shared_vocab=True requires vocab_output_dir."
                )
