"""Neural word alignment using the awesome-align approach.

Uses the ``aneuraz/awesome-align-with-co`` model (fine-tuned mBERT) from
HuggingFace to produce word-level alignments in Pharaoh format.  Inference
runs entirely via the ``transformers`` library; no separate ``awesome-align``
pip package is required.

Reference:
    Dou & Neubig (2021) — Word Alignment by Fine-tuning Embeddings on
    Parallel Corpora. EACL 2021. https://aclanthology.org/2021.eacl-main.181
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from bilingual_embeddings.core.base import BaseAligner

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "aneuraz/awesome-align-with-co"
_DEFAULT_LAYER = 8          # 0-indexed transformer layer for attention extraction
_BERT_MAX_TOKENS = 512      # hard limit for BERT-family models


class AwesomeAligner(BaseAligner):
    """Word aligner using fine-tuned multilingual BERT cross-attention.

    Extracts word alignments from the average attention weights at a specified
    transformer layer.  Supports two extraction methods:

    * ``inter`` (default) — intersection of forward and backward argmax
      alignments.  Higher precision, may leave some words unaligned.
    * ``argmax`` — forward argmax only.  Every source word gets exactly one
      aligned target word.

    Args:
        config: Optional configuration dict (passed to BaseAligner).
        model_name: HuggingFace model identifier or local path.
        device: Torch device string, e.g. ``'cpu'``, ``'cuda'``, ``'cuda:0'``.
        method: Alignment extraction method — ``'inter'`` or ``'argmax'``.
        align_layer: 0-indexed transformer layer whose attention is used.
        softmax_threshold: Minimum normalised attention weight to consider
            for a link.  Pairs below this are dropped even if they are the
            argmax.  Set to 0 to disable.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        model_name: str = _DEFAULT_MODEL,
        device: str = "cpu",
        method: str = "inter",
        align_layer: int = _DEFAULT_LAYER,
        softmax_threshold: float = 0.001,
    ) -> None:
        super().__init__(config or {})
        self.model_name = model_name
        self.device_str = device
        self.method = method
        self.align_layer = align_layer
        self.softmax_threshold = softmax_threshold

        self._tokenizer = None
        self._model = None
        self._device = None

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """Download and load the tokenizer and model onto the target device."""
        import torch
        from transformers import AutoModel, AutoTokenizer

        logger.info("Loading awesome-align model: %s", self.model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(
            self.model_name, output_attentions=True
        )

        self._device = torch.device(self.device_str)
        self._model = self._model.to(self._device)
        self._model.eval()
        logger.info(
            "Model loaded on device=%s (layer=%d, method=%s)",
            self._device, self.align_layer, self.method,
        )

    def _ensure_loaded(self) -> None:
        if self._model is None:
            self.load_model()

    # ------------------------------------------------------------------
    # BaseAligner interface
    # ------------------------------------------------------------------

    def train(
        self,
        source_sentences: List[List[str]],
        target_sentences: List[List[str]],
    ) -> None:
        """Not supported — AwesomeAligner uses pre-trained models."""
        raise NotImplementedError(
            "AwesomeAligner uses pre-trained weights.  Fine-tune with the "
            "official awesome-align training scripts if needed."
        )

    def align(
        self,
        source_sentence: List[str],
        target_sentence: List[str],
    ) -> List[Tuple[int, int]]:
        """Align a single sentence pair.

        Args:
            source_sentence: Tokenized source words (whitespace-split).
            target_sentence: Tokenized target words (whitespace-split).

        Returns:
            List of ``(src_word_idx, tgt_word_idx)`` pairs (0-based).
        """
        self._ensure_loaded()
        return self._align_pair(source_sentence, target_sentence)

    def align_batch(
        self,
        src_sentences: List[List[str]],
        tgt_sentences: List[List[str]],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> List[List[Tuple[int, int]]]:
        """Align multiple sentence pairs.

        Args:
            src_sentences: List of tokenized source sentences.
            tgt_sentences: List of tokenized target sentences.
            batch_size: Number of pairs to process per GPU batch.
            show_progress: Print a progress indicator every 100 pairs.

        Returns:
            List of alignment lists, one per sentence pair.
        """
        self._ensure_loaded()
        results = []
        n = len(src_sentences)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            for i in range(start, end):
                results.append(self._align_pair(src_sentences[i], tgt_sentences[i]))
            if show_progress and (end % 500 == 0 or end == n):
                logger.info("  aligned %d / %d pairs", end, n)
        return results

    def save(self, path: str) -> None:
        """Save aligner configuration to ``path.json``."""
        cfg = {
            "model_name": self.model_name,
            "method": self.method,
            "align_layer": self.align_layer,
            "softmax_threshold": self.softmax_threshold,
        }
        out = Path(path)
        if out.suffix != ".json":
            out = out.with_suffix(".json")
        out.write_text(json.dumps(cfg, indent=2))
        logger.info("Saved aligner config to %s", out)

    def load(self, path: str) -> None:
        """Load aligner configuration from ``path.json`` and reload model."""
        cfg_path = Path(path)
        if cfg_path.suffix != ".json":
            cfg_path = cfg_path.with_suffix(".json")
        cfg = json.loads(cfg_path.read_text())
        self.model_name = cfg.get("model_name", self.model_name)
        self.method = cfg.get("method", self.method)
        self.align_layer = cfg.get("align_layer", self.align_layer)
        self.softmax_threshold = cfg.get("softmax_threshold", self.softmax_threshold)
        self._model = None  # force reload
        logger.info("Loaded aligner config from %s", cfg_path)

    # ------------------------------------------------------------------
    # Alignment extraction
    # ------------------------------------------------------------------

    def _align_pair(
        self,
        src_words: List[str],
        tgt_words: List[str],
    ) -> List[Tuple[int, int]]:
        """Core alignment logic for one sentence pair."""
        import torch

        if not src_words or not tgt_words:
            return []

        tok = self._tokenizer
        unk = tok.unk_token or "[UNK]"

        # Tokenize each word into subwords
        src_subs = [tok.tokenize(w) or [unk] for w in src_words]
        tgt_subs = [tok.tokenize(w) or [unk] for w in tgt_words]

        # Flat subword lists and word-id mapping
        src_flat, src_wid = _flatten(src_subs)
        tgt_flat, tgt_wid = _flatten(tgt_subs)

        # Truncate if joint sequence would exceed BERT limit
        # Format: [CLS] src [SEP] tgt [SEP] → 3 special tokens overhead
        budget = _BERT_MAX_TOKENS - 3
        if len(src_flat) + len(tgt_flat) > budget:
            half = budget // 2
            src_flat = src_flat[:half]
            src_wid = src_wid[:half]
            tgt_flat = tgt_flat[:budget - len(src_flat):]
            tgt_wid = tgt_wid[:budget - len(src_flat):]

        # Build input ids
        cls_id = tok.cls_token_id
        sep_id = tok.sep_token_id
        src_ids = tok.convert_tokens_to_ids(src_flat)
        tgt_ids = tok.convert_tokens_to_ids(tgt_flat)
        input_ids = [cls_id] + src_ids + [sep_id] + tgt_ids + [sep_id]

        n_src_sub = len(src_flat)
        n_tgt_sub = len(tgt_flat)
        src_offset = 1                       # first src subtoken position
        tgt_offset = src_offset + n_src_sub + 1  # skip [SEP]

        ids_tensor = torch.tensor([input_ids], device=self._device)

        with torch.no_grad():
            outputs = self._model(ids_tensor, output_attentions=True)

        # Average attention over all heads at the chosen layer
        # attentions[layer]: (batch=1, heads, seq, seq)
        attn = outputs.attentions[self.align_layer]  # (1, H, S, S)
        attn = attn.squeeze(0).mean(dim=0).cpu().numpy()  # (S, S)

        # Extract src→tgt and tgt→src attention submatrices
        attn_fwd = attn[
            src_offset: src_offset + n_src_sub,
            tgt_offset: tgt_offset + n_tgt_sub,
        ]  # (n_src_sub, n_tgt_sub)
        attn_bwd = attn[
            tgt_offset: tgt_offset + n_tgt_sub,
            src_offset: src_offset + n_src_sub,
        ]  # (n_tgt_sub, n_src_sub)

        # Aggregate subword attention → word attention
        n_src_w = len(src_words)
        n_tgt_w = len(tgt_words)
        word_fwd, word_bwd = _aggregate_to_words(
            attn_fwd, attn_bwd, src_wid[:n_src_sub], tgt_wid[:n_tgt_sub],
            n_src_w, n_tgt_w,
        )

        # Normalise rows (fwd) and columns (bwd) to get probabilities
        _row_normalise(word_fwd)
        _col_normalise(word_bwd)

        # Extract word-level alignment pairs
        return self._extract_pairs(word_fwd, word_bwd, n_src_w, n_tgt_w)

    def _extract_pairs(
        self,
        fwd: np.ndarray,
        bwd: np.ndarray,
        n_src: int,
        n_tgt: int,
    ) -> List[Tuple[int, int]]:
        """Apply the chosen extraction method to produce word-pair indices."""
        thr = self.softmax_threshold

        if self.method == "inter":
            fwd_set: set = set()
            for i in range(n_src):
                j = int(np.argmax(fwd[i]))
                if fwd[i, j] >= thr:
                    fwd_set.add((i, j))
            bwd_set: set = set()
            for j in range(n_tgt):
                i = int(np.argmax(bwd[:, j]))
                if bwd[i, j] >= thr:
                    bwd_set.add((i, j))
            return sorted(fwd_set & bwd_set)

        else:  # argmax (forward only)
            pairs = []
            for i in range(n_src):
                j = int(np.argmax(fwd[i]))
                if fwd[i, j] >= thr:
                    pairs.append((i, j))
            return pairs


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _flatten(
    word_subs: List[List[str]],
) -> Tuple[List[str], List[int]]:
    """Return flat subtoken list and a word-id list (same length)."""
    flat: List[str] = []
    word_ids: List[int] = []
    for wi, subs in enumerate(word_subs):
        for sub in subs:
            flat.append(sub)
            word_ids.append(wi)
    return flat, word_ids


def _aggregate_to_words(
    attn_fwd: np.ndarray,
    attn_bwd: np.ndarray,
    src_wid: List[int],
    tgt_wid: List[int],
    n_src_w: int,
    n_tgt_w: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sum subword attention into word-level matrices."""
    word_fwd = np.zeros((n_src_w, n_tgt_w))
    word_bwd = np.zeros((n_src_w, n_tgt_w))

    for si, sw in enumerate(src_wid):
        if sw >= n_src_w:
            continue
        for ti, tw in enumerate(tgt_wid):
            if tw >= n_tgt_w:
                continue
            if si < attn_fwd.shape[0] and ti < attn_fwd.shape[1]:
                word_fwd[sw, tw] += attn_fwd[si, ti]
            if ti < attn_bwd.shape[0] and si < attn_bwd.shape[1]:
                word_bwd[sw, tw] += attn_bwd[ti, si]

    return word_fwd, word_bwd


def _row_normalise(m: np.ndarray) -> None:
    """Normalise each row of m in-place (uniform fallback for zero rows)."""
    sums = m.sum(axis=1, keepdims=True)
    uniform = 1.0 / max(m.shape[1], 1)
    sums_safe = np.where(sums > 0, sums, 1.0)
    m[:] = np.where(sums > 0, m / sums_safe, uniform)


def _col_normalise(m: np.ndarray) -> None:
    """Normalise each column of m in-place (uniform fallback for zero cols)."""
    sums = m.sum(axis=0, keepdims=True)
    uniform = 1.0 / max(m.shape[0], 1)
    sums_safe = np.where(sums > 0, sums, 1.0)
    m[:] = np.where(sums > 0, m / sums_safe, uniform)


# ------------------------------------------------------------------
# Pharaoh format utilities (standalone, no class needed)
# ------------------------------------------------------------------


def pairs_to_pharaoh(pairs: List[Tuple[int, int]]) -> str:
    """Convert list of (i, j) pairs to Pharaoh format string."""
    return " ".join(f"{i}-{j}" for i, j in pairs)


def pharaoh_to_pairs(pharaoh: str) -> List[Tuple[int, int]]:
    """Parse a Pharaoh format string into (i, j) pairs."""
    pairs = []
    for token in pharaoh.strip().split():
        parts = token.split("-")
        if len(parts) == 2:
            try:
                pairs.append((int(parts[0]), int(parts[1])))
            except ValueError:
                continue
    return pairs
