"""Configuration dataclass for continued MLM pre-training (DAPT)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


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
        logging_steps: Log every N steps.
        dataloader_num_workers: Number of DataLoader worker processes.
        seed: Random seed for reproducibility.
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
    logging_steps: int = 100
    dataloader_num_workers: int = 4
    seed: int = 42

    def validate(self) -> None:
        """Raise ValueError if required fields are missing."""
        if self.use_parallel_for_training:
            if not self.corpus_src or not self.corpus_tgt:
                raise ValueError(
                    "use_parallel_for_training=True requires corpus_src and corpus_tgt."
                )
        else:
            if not self.src_corpus or not self.tgt_corpus:
                raise ValueError(
                    "use_parallel_for_training=False requires src_corpus and tgt_corpus."
                )
        if self.shared_vocab:
            if not self.vocab_output_dir:
                raise ValueError(
                    "shared_vocab=True requires vocab_output_dir."
                )
