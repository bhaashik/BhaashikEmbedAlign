"""Dataset classes for MLM pre-training.

Two dataset types are provided:

MonolingualDataset
    Loads two separate monolingual corpus files (src + tgt) and concatenates
    them into a single stream for MLM.

ParallelToMonolingualDataset
    Loads a parallel corpus (two aligned files) and exposes *both sides* as
    a single monolingual stream — allowing the same parallel data used for
    NMT and word-alignment to also serve as the MLM pre-training corpus.

Both datasets emit tokenized, fixed-length input_ids tensors.  The MLM
masking is applied dynamically at collation time via HuggingFace's
DataCollatorForLanguageModeling.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class MonolingualDataset(Dataset):
    """Concatenated src + tgt monolingual sentences for MLM pre-training.

    Args:
        src_corpus: Path to source-side corpus (one sentence per line).
        tgt_corpus: Path to target-side corpus (one sentence per line).
        tokenizer: HuggingFace tokenizer.
        max_seq_length: Maximum number of tokens per example.
        max_samples: Optional cap on total sentences loaded (useful for
            smoke-testing with --max-train-samples).
    """

    def __init__(
        self,
        src_corpus: str,
        tgt_corpus: str,
        tokenizer,
        max_seq_length: int = 128,
        max_samples: Optional[int] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

        src_lines = _read_lines(src_corpus)
        tgt_lines = _read_lines(tgt_corpus)
        all_lines = src_lines + tgt_lines

        if max_samples is not None:
            all_lines = all_lines[:max_samples]

        logger.info(
            "MonolingualDataset: %d src + %d tgt = %d total lines",
            len(src_lines),
            len(tgt_lines),
            len(all_lines),
        )
        self.encodings = self._tokenize(all_lines)

    def _tokenize(self, lines: List[str]) -> Dict[str, torch.Tensor]:
        return self.tokenizer(
            lines,
            truncation=True,
            max_length=self.max_seq_length,
            padding="max_length",
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {k: v[idx] for k, v in self.encodings.items()}


class ParallelToMonolingualDataset(Dataset):
    """Both sides of a parallel corpus presented as a monolingual stream.

    The src and tgt files are read independently and then concatenated,
    exactly as in MonolingualDataset — but derived from a single parallel
    corpus.  This allows the parallel data that will later be word-aligned
    to also serve as the MLM pre-training corpus.

    Args:
        parallel_src: Path to source side of the parallel corpus.
        parallel_tgt: Path to target side of the parallel corpus.
        tokenizer: HuggingFace tokenizer.
        max_seq_length: Maximum number of tokens per example.
        max_samples: Optional cap on total sentences.
    """

    def __init__(
        self,
        parallel_src: str,
        parallel_tgt: str,
        tokenizer,
        max_seq_length: int = 128,
        max_samples: Optional[int] = None,
    ) -> None:
        self._inner = MonolingualDataset(
            src_corpus=parallel_src,
            tgt_corpus=parallel_tgt,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            max_samples=max_samples,
        )

    def __len__(self) -> int:
        return len(self._inner)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self._inner[idx]


class TextListDataset(Dataset):
    """Tokenized text-list dataset for MLM-compatible objectives.

    This supports TLM text sequences and mixed MLM/TLM streams while continuing
    to use HuggingFace's MLM collator for dynamic masking.
    """

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer,
        max_seq_length: int = 128,
        max_samples: Optional[int] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        selected = list(texts)
        if max_samples is not None:
            selected = selected[:max_samples]
        self.encodings = self._tokenize(selected)

    def _tokenize(self, lines: List[str]) -> Dict[str, torch.Tensor]:
        return self.tokenizer(
            lines,
            truncation=True,
            max_length=self.max_seq_length,
            padding="max_length",
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {k: v[idx] for k, v in self.encodings.items()}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _read_lines(path: str) -> List[str]:
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    lines = [ln for ln in lines if ln]
    logger.debug("Read %d non-empty lines from %s", len(lines), path)
    return lines
