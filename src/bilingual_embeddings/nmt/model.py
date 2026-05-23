"""NMT encoder-decoder model construction.

Builds an encoder-decoder model using HuggingFace's EncoderDecoderModel,
initializing both the encoder and decoder from the DAPT-trained checkpoint.
This follows the paper's approach of initializing the NMT model from XLM
pre-trained weights (here replaced by the continued-pretrained MuRIL checkpoint).
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def build_nmt_model(
    encoder_path: str,
    tokenizer=None,
    decoder_path: Optional[str] = None,
):
    """Build an EncoderDecoderModel from a pre-trained encoder checkpoint.

    Both encoder and decoder are initialized from *encoder_path*.  This
    reuses the DAPT-adapted language model representations for both encoding
    and decoding, which is standard practice when no separate decoder
    checkpoint exists.

    Args:
        encoder_path: Path to (or HuggingFace ID of) the pre-trained /
            DAPT-trained encoder checkpoint.
        tokenizer: Tokenizer instance (used to set special-token IDs on the
            model config).  If None, these config fields are skipped and
            must be set manually.
        decoder_path: Optional separate decoder checkpoint.  Defaults to
            *encoder_path* (tied encoder-decoder initialization).

    Returns:
        A configured EncoderDecoderModel ready for seq2seq fine-tuning.
    """
    try:
        from transformers import EncoderDecoderModel
    except ImportError:
        raise ImportError("transformers not installed: pip install transformers")

    dec_path = decoder_path or encoder_path

    logger.info(
        "Building EncoderDecoderModel: encoder=%s  decoder=%s",
        encoder_path,
        dec_path,
    )
    model = EncoderDecoderModel.from_encoder_decoder_pretrained(
        encoder_path,
        dec_path,
    )

    # ------------------------------------------------------------------ #
    # Required config settings for seq2seq generation / loss computation  #
    # ------------------------------------------------------------------ #
    if tokenizer is not None:
        cls_id = tokenizer.cls_token_id
        sep_id = tokenizer.sep_token_id
        pad_id = tokenizer.pad_token_id

        model.config.decoder_start_token_id = cls_id
        model.config.eos_token_id = sep_id
        model.config.pad_token_id = pad_id

        # Propagate to sub-configs
        model.config.encoder.pad_token_id = pad_id
        model.config.decoder.pad_token_id = pad_id

    # Disable encoder causal-LM head (not needed; the decoder does generation)
    model.config.tie_word_embeddings = False

    n_enc = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    n_dec = sum(p.numel() for p in model.decoder.parameters()) / 1e6
    logger.info(
        "NMT model ready: encoder=%.1f M params, decoder=%.1f M params",
        n_enc,
        n_dec,
    )
    return model
