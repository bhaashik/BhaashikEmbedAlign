"""Dedicated alignment layer and TransformerWordAligner.

Implements the alignment layer from Song et al. (2020) "Towards Better Word
Alignment in Transformer", Section III-B / Figure 2:

Architecture
------------
Given:
  - H  = encoder final hidden states         (B, S, d)
  - X  = source token embeddings             (B, S, d)
  - Z  = decoder final hidden states         (B, T, d)

1.  Averaged context:  V = K = 0.5 * (H + X)           (B, S, d)
2.  Query projection:  Q = Z @ W_Q                       (B, T, d)
3.  Key projection:    K' = V @ W_K                      (B, S, d)
4.  Attention scores:  scores = Q @ K'.T / sqrt(d)       (B, T, S)
5.  Alignment matrix:  alpha = softmax(scores, dim=-1)   (B, T, S)
6.  Context vector:    c = alpha @ V                      (B, T, d)
7.  Word logits:       logits = c @ W_out                (B, T, src_vocab)

The output_proj (W_out) is initialized from the pre-trained model's input
embedding matrix, following the paper's initialization scheme (§III-B).

TransformerWordAligner
----------------------
Wraps a trained NMT + AlignmentLayer checkpoint and implements the
BaseAligner interface so it can be used wherever AwesomeAligner is used.
Subword-to-word aggregation reuses the _flatten / _aggregate helpers from
alignment/word_aligner.py.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from bilingual_embeddings.core.base import BaseAligner

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Alignment Layer (PyTorch Module)
# ---------------------------------------------------------------------------


class AlignmentLayer(nn.Module):
    """Dedicated target→source cross-attention alignment module.

    Args:
        d_model: Hidden dimension of the encoder / decoder.
        src_vocab_size: Source vocabulary size (for the word-prediction
            output projection).
    """

    def __init__(self, d_model: int, src_vocab_size: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.src_vocab_size = src_vocab_size
        self.scale = d_model ** -0.5

        # Single-head cross-attention projections (paper uses 1 alignment head)
        self.query_proj = nn.Linear(d_model, d_model, bias=False)
        self.key_proj = nn.Linear(d_model, d_model, bias=False)

        # Linear → source vocab logits.  Will be initialized from pre-trained
        # input embedding weights via init_output_from_embeddings().
        self.output_proj = nn.Linear(d_model, src_vocab_size, bias=False)

    # ------------------------------------------------------------------ #
    # Forward pass                                                         #
    # ------------------------------------------------------------------ #

    def forward(
        self,
        decoder_hidden: torch.Tensor,
        encoder_hidden: torch.Tensor,
        src_embeddings: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute the alignment matrix and word-prediction logits.

        Args:
            decoder_hidden: Decoder final hidden states  (B, T, d).
            encoder_hidden: Encoder output hidden states (B, S, d).
            src_embeddings: Source token embedding lookup (B, S, d).
            src_key_padding_mask: Boolean mask (B, S); True = padding
                position to be ignored in attention.

        Returns:
            alpha:       Soft alignment matrix  (B, T, S) — values in [0,1],
                         summing to 1 over the S dimension.
            word_logits: Source word-prediction logits (B, T, src_vocab_size).
        """
        # Averaged context V (paper eq. 4)
        context = 0.5 * (encoder_hidden + src_embeddings)  # (B, S, d)

        Q = self.query_proj(decoder_hidden)   # (B, T, d)
        K = self.key_proj(context)            # (B, S, d)

        scores = torch.bmm(Q, K.transpose(1, 2)) * self.scale  # (B, T, S)

        if src_key_padding_mask is not None:
            # Expand mask: (B, S) → (B, 1, S) for broadcasting over T
            scores = scores.masked_fill(
                src_key_padding_mask.unsqueeze(1), float("-inf")
            )

        alpha = torch.softmax(scores, dim=-1)  # (B, T, S)

        # Weighted context → source vocabulary logits
        ctx = torch.bmm(alpha, context)        # (B, T, d)
        word_logits = self.output_proj(ctx)    # (B, T, src_vocab_size)

        return alpha, word_logits

    # ------------------------------------------------------------------ #
    # Initialization helper                                                #
    # ------------------------------------------------------------------ #

    def init_output_from_embeddings(self, embedding_weight: torch.Tensor) -> None:
        """Initialize output_proj from the pre-trained embedding matrix.

        The paper (§III-B) initializes the output projection from the XLM
        output embeddings.  Here we use the encoder's input embedding matrix,
        which plays the same role.

        Args:
            embedding_weight: Weight tensor of shape (vocab_size, d_model)
                from the pre-trained model's token embedding layer.
        """
        with torch.no_grad():
            if embedding_weight.shape[0] != self.src_vocab_size:
                logger.warning(
                    "Embedding weight size %d != src_vocab_size %d; "
                    "skipping initialization.",
                    embedding_weight.shape[0],
                    self.src_vocab_size,
                )
                return
            # output_proj.weight has shape (src_vocab_size, d_model)
            self.output_proj.weight.copy_(embedding_weight)
        logger.info(
            "AlignmentLayer.output_proj initialized from pre-trained embeddings "
            "(vocab_size=%d, d_model=%d).",
            self.src_vocab_size,
            self.d_model,
        )


# ---------------------------------------------------------------------------
# TransformerWordAligner — BaseAligner interface
# ---------------------------------------------------------------------------


class TransformerWordAligner(BaseAligner):
    """Word aligner using the trained NMT + AlignmentLayer checkpoint.

    This class implements the BaseAligner interface so it can be used
    wherever AwesomeAligner is used.  At inference time it runs a forward
    pass through the NMT encoder-decoder and the AlignmentLayer, extracts
    the soft alignment matrix alpha, then converts it to hard word-level
    alignments using the same argmax/inter methods as AwesomeAligner.

    Args:
        config: Optional config dict passed to BaseAligner.
        nmt_model_path: Path to the saved NMT EncoderDecoderModel directory.
        align_layer_path: Path to the saved AlignmentLayer state dict (.pt).
        device: Torch device string.
        method: Alignment extraction: ``'inter'`` (intersection of fwd+bwd
            argmax, higher precision) or ``'argmax'`` (fwd argmax only).
        softmax_threshold: Minimum alignment weight to consider.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        nmt_model_path: str = "",
        align_layer_path: str = "",
        device: str = "cpu",
        method: str = "inter",
        softmax_threshold: float = 0.001,
    ) -> None:
        super().__init__(config or {})
        self.nmt_model_path = nmt_model_path
        self.align_layer_path = align_layer_path
        self.device_str = device
        self.method = method
        self.softmax_threshold = softmax_threshold

        self._nmt_model = None
        self._align_layer = None
        self._tokenizer = None
        self._device = None

    # ------------------------------------------------------------------ #
    # Model loading                                                        #
    # ------------------------------------------------------------------ #

    def load_model(self) -> None:
        """Load the NMT model, AlignmentLayer, and tokenizer."""
        from transformers import AutoTokenizer, EncoderDecoderModel

        logger.info("Loading NMT model from: %s", self.nmt_model_path)
        self._device = torch.device(self.device_str)
        self._tokenizer = AutoTokenizer.from_pretrained(self.nmt_model_path)
        self._nmt_model = EncoderDecoderModel.from_pretrained(self.nmt_model_path)
        self._nmt_model = self._nmt_model.to(self._device)
        self._nmt_model.eval()

        # Load alignment layer
        if self.align_layer_path:
            align_path = Path(self.align_layer_path)
            meta_path = align_path.with_suffix(".json")
            if meta_path.exists():
                meta = json.loads(meta_path.read_text())
                d_model = meta["d_model"]
                vocab_size = meta["src_vocab_size"]
            else:
                d_model = self._nmt_model.config.encoder.hidden_size
                vocab_size = self._tokenizer.vocab_size

            self._align_layer = AlignmentLayer(d_model=d_model, src_vocab_size=vocab_size)
            state = torch.load(str(align_path), map_location=self._device)
            self._align_layer.load_state_dict(state)
            self._align_layer = self._align_layer.to(self._device)
            self._align_layer.eval()
            logger.info("AlignmentLayer loaded from %s", align_path)

    def _ensure_loaded(self) -> None:
        if self._nmt_model is None:
            self.load_model()

    # ------------------------------------------------------------------ #
    # BaseAligner interface                                                #
    # ------------------------------------------------------------------ #

    def train(
        self,
        source_sentences: List[List[str]],
        target_sentences: List[List[str]],
    ) -> None:
        """Not implemented here — use AlignmentTrainer for training."""
        raise NotImplementedError(
            "Training is done via AlignmentTrainer.  "
            "Use TransformerWordAligner for inference only."
        )

    def align(
        self,
        source_sentence: List[str],
        target_sentence: List[str],
    ) -> List[Tuple[int, int]]:
        """Align a single sentence pair (whitespace-tokenized words).

        Args:
            source_sentence: Tokenized source words.
            target_sentence: Tokenized target words.

        Returns:
            List of (src_word_idx, tgt_word_idx) pairs (0-based).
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
            batch_size: Pairs per forward pass.
            show_progress: Log progress every 500 pairs.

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
            "nmt_model_path": self.nmt_model_path,
            "align_layer_path": self.align_layer_path,
            "method": self.method,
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
        self.nmt_model_path = cfg.get("nmt_model_path", self.nmt_model_path)
        self.align_layer_path = cfg.get("align_layer_path", self.align_layer_path)
        self.method = cfg.get("method", self.method)
        self.softmax_threshold = cfg.get("softmax_threshold", self.softmax_threshold)
        self._nmt_model = None  # force reload
        logger.info("Loaded aligner config from %s", cfg_path)

    # ------------------------------------------------------------------ #
    # Alignment extraction                                                 #
    # ------------------------------------------------------------------ #

    def _align_pair(
        self,
        src_words: List[str],
        tgt_words: List[str],
    ) -> List[Tuple[int, int]]:
        """Extract word alignments for one sentence pair."""
        if not src_words or not tgt_words:
            return []

        tok = self._tokenizer
        unk = tok.unk_token or "[UNK]"

        # Subword tokenize each word
        src_subs = [tok.tokenize(w) or [unk] for w in src_words]
        tgt_subs = [tok.tokenize(w) or [unk] for w in tgt_words]

        src_flat, src_wid = _flatten(src_subs)
        tgt_flat, tgt_wid = _flatten(tgt_subs)

        # Build input tensors
        src_ids = tok.convert_tokens_to_ids(src_flat)
        tgt_ids = tok.convert_tokens_to_ids(tgt_flat)

        cls_id = tok.cls_token_id
        sep_id = tok.sep_token_id
        pad_id = tok.pad_token_id or 0

        src_input_ids = torch.tensor(
            [[cls_id] + src_ids + [sep_id]], device=self._device
        )
        tgt_input_ids = torch.tensor(
            [[cls_id] + tgt_ids + [sep_id]], device=self._device
        )
        src_mask = torch.ones_like(src_input_ids)
        tgt_mask = torch.ones_like(tgt_input_ids)

        with torch.no_grad():
            enc_out = self._nmt_model.encoder(
                input_ids=src_input_ids,
                attention_mask=src_mask,
                output_hidden_states=True,
            )
            dec_out = self._nmt_model.decoder(
                input_ids=tgt_input_ids,
                attention_mask=tgt_mask,
                encoder_hidden_states=enc_out.last_hidden_state,
                encoder_attention_mask=src_mask,
                output_hidden_states=True,
            )

            encoder_hidden = enc_out.last_hidden_state  # (1, S+2, d)
            decoder_hidden = dec_out.hidden_states[-1]  # (1, T+2, d)

            # Source embeddings (including CLS/SEP tokens)
            src_emb = self._nmt_model.encoder.embeddings.word_embeddings(src_input_ids)

            if self._align_layer is not None:
                # Padding mask: False everywhere (no padding in single pair)
                alpha, _ = self._align_layer(
                    decoder_hidden=decoder_hidden,
                    encoder_hidden=encoder_hidden,
                    src_embeddings=src_emb,
                )
            else:
                raise RuntimeError("AlignmentLayer not loaded.")

        # alpha: (1, T+2, S+2) — strip CLS/SEP special tokens
        alpha_np = alpha.squeeze(0).cpu().numpy()  # (T+2, S+2)
        # src: positions 1..n_src_sub, tgt: positions 1..n_tgt_sub
        n_src_sub = len(src_flat)
        n_tgt_sub = len(tgt_flat)
        alpha_np = alpha_np[1: 1 + n_tgt_sub, 1: 1 + n_src_sub]  # (T_sub, S_sub)

        # Aggregate subword → word alignment matrix
        n_src_w = len(src_words)
        n_tgt_w = len(tgt_words)
        word_alpha = _aggregate_subword_to_word(
            alpha_np,
            src_wid[:n_src_sub],
            tgt_wid[:n_tgt_sub],
            n_src_w,
            n_tgt_w,
        )
        # Row-normalise
        row_sums = word_alpha.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        word_alpha = word_alpha / row_sums

        return self._extract_pairs(word_alpha, n_tgt_w, n_src_w)

    def _extract_pairs(
        self,
        word_alpha: np.ndarray,
        n_tgt: int,
        n_src: int,
    ) -> List[Tuple[int, int]]:
        """Apply argmax or inter extraction to the word-level alpha matrix.

        Note: word_alpha[t, s] is the probability that target word t aligns
        to source word s.  Pairs are returned as (src_idx, tgt_idx) to match
        Pharaoh convention.
        """
        thr = self.softmax_threshold

        if self.method == "inter":
            # Forward: for each tgt word, best src
            fwd: set = set()
            for t in range(n_tgt):
                s = int(np.argmax(word_alpha[t]))
                if word_alpha[t, s] >= thr:
                    fwd.add((s, t))
            # Backward: for each src word, best tgt
            bwd: set = set()
            for s in range(n_src):
                t = int(np.argmax(word_alpha[:, s]))
                if word_alpha[t, s] >= thr:
                    bwd.add((s, t))
            return sorted(fwd & bwd)

        else:  # argmax (fwd only)
            pairs = []
            for t in range(n_tgt):
                s = int(np.argmax(word_alpha[t]))
                if word_alpha[t, s] >= thr:
                    pairs.append((s, t))
            return pairs


# ---------------------------------------------------------------------------
# Helpers (subword ↔ word mapping)
# ---------------------------------------------------------------------------


def _flatten(
    word_subs: List[List[str]],
) -> Tuple[List[str], List[int]]:
    """Return flat subtoken list and word-id list."""
    flat: List[str] = []
    word_ids: List[int] = []
    for wi, subs in enumerate(word_subs):
        for sub in subs:
            flat.append(sub)
            word_ids.append(wi)
    return flat, word_ids


def _aggregate_subword_to_word(
    alpha_sub: np.ndarray,
    src_wid: List[int],
    tgt_wid: List[int],
    n_src_w: int,
    n_tgt_w: int,
) -> np.ndarray:
    """Sum subword alignment weights into word-level matrix.

    alpha_sub: (n_tgt_sub, n_src_sub)
    Returns: word_alpha of shape (n_tgt_w, n_src_w).
    """
    word_alpha = np.zeros((n_tgt_w, n_src_w))
    for ti, tw in enumerate(tgt_wid):
        if tw >= n_tgt_w:
            continue
        for si, sw in enumerate(src_wid):
            if sw >= n_src_w:
                continue
            if ti < alpha_sub.shape[0] and si < alpha_sub.shape[1]:
                word_alpha[tw, sw] += alpha_sub[ti, si]
    return word_alpha
