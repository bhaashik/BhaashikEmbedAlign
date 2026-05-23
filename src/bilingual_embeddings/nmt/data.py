"""Dataset class for NMT fine-tuning on parallel sentence pairs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class ParallelDataset(Dataset):
    """Tokenized parallel sentence pairs for seq2seq NMT training.

    Encodes source sentences as encoder input_ids / attention_mask, and
    target sentences as decoder labels.  Padding positions in labels are
    set to -100 so they are ignored by cross-entropy loss.

    Args:
        src_file: Path to source-side corpus (one sentence per line).
        tgt_file: Path to target-side corpus (one sentence per line).
        tokenizer: HuggingFace tokenizer (shared for both sides).
        max_src_len: Maximum source token length (default: 128).
        max_tgt_len: Maximum target token length (default: 128).
        max_samples: Optional cap on examples loaded.
    """

    def __init__(
        self,
        src_file: str,
        tgt_file: str,
        tokenizer,
        max_src_len: int = 128,
        max_tgt_len: int = 128,
        max_samples: Optional[int] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

        src_lines = _read_lines(src_file)
        tgt_lines = _read_lines(tgt_file)

        if len(src_lines) != len(tgt_lines):
            raise ValueError(
                f"Parallel corpus mismatch: {len(src_lines)} src lines vs "
                f"{len(tgt_lines)} tgt lines in {src_file} / {tgt_file}"
            )

        if max_samples is not None:
            src_lines = src_lines[:max_samples]
            tgt_lines = tgt_lines[:max_samples]

        logger.info(
            "ParallelDataset: %d sentence pairs (src=%s, tgt=%s)",
            len(src_lines),
            src_file,
            tgt_file,
        )

        # Encode source
        self.src_enc = tokenizer(
            src_lines,
            truncation=True,
            max_length=max_src_len,
            padding="max_length",
            return_tensors="pt",
        )

        # Encode target — labels use -100 for padding (ignored by cross-entropy)
        tgt_enc = tokenizer(
            tgt_lines,
            truncation=True,
            max_length=max_tgt_len,
            padding="max_length",
            return_tensors="pt",
        )
        labels = tgt_enc["input_ids"].clone()
        pad_id = tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
        self.labels = labels
        self.tgt_attention_mask = tgt_enc["attention_mask"]

    def __len__(self) -> int:
        return self.src_enc["input_ids"].shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.src_enc["input_ids"][idx],
            "attention_mask": self.src_enc["attention_mask"][idx],
            "decoder_input_ids": self.tgt_attention_mask[idx],  # used as mask proxy
            "labels": self.labels[idx],
        }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _read_lines(path: str) -> List[str]:
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    lines = [ln for ln in lines if ln]
    return lines
