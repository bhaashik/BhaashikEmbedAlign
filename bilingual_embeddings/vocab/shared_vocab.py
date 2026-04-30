"""Shared vocabulary utilities for bilingual transformer training.

Two modes are supported:

shared_vocab=False (default)
    Reuse the tokenizer from the chosen base multilingual model (e.g. MuRIL).
    No training is needed; MuRIL's WordPiece vocabulary already covers all
    Devanagari scripts used in bho/hi/mai/mag.

shared_vocab=True (follows paper exactly)
    Train a new SentencePiece BPE model on the combined src+tgt monolingual
    text, then wrap it as a HuggingFace PreTrainedTokenizerFast.  This
    approach is only recommended when the corpus is large enough to justify
    reducing the head-start provided by the pre-trained model weights.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


def prepare_tokenizer(
    src_lang: str,
    tgt_lang: str,
    model_name: str = "google/muril-base-cased",
    shared_vocab: bool = False,
    shared_vocab_size: int = 40_000,
    src_corpus: Optional[str] = None,
    tgt_corpus: Optional[str] = None,
    output_dir: Optional[str] = None,
):
    """Return a tokenizer appropriate for the language pair.

    Args:
        src_lang: BCP-47 / ISO-639 source language code (for logging only).
        tgt_lang: BCP-47 / ISO-639 target language code (for logging only).
        model_name: HuggingFace model identifier for the base multilingual model.
        shared_vocab: If True, train a new SentencePiece BPE tokenizer on the
            combined monolingual corpora.  If False (default), load the
            tokenizer that ships with *model_name*.
        shared_vocab_size: Target vocabulary size when shared_vocab=True.
        src_corpus: Path to the source-language monolingual corpus.
            Required when shared_vocab=True.
        tgt_corpus: Path to the target-language monolingual corpus.
            Required when shared_vocab=True.
        output_dir: Directory to save the trained SentencePiece model when
            shared_vocab=True.  Required when shared_vocab=True.

    Returns:
        A HuggingFace tokenizer (PreTrainedTokenizer or PreTrainedTokenizerFast).
    """
    from transformers import AutoTokenizer

    if not shared_vocab:
        logger.info(
            "Loading tokenizer from base model: %s (src=%s, tgt=%s)",
            model_name,
            src_lang,
            tgt_lang,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        _verify_tokenizer(tokenizer, src_lang, tgt_lang)
        return tokenizer

    # ------------------------------------------------------------------ #
    # shared_vocab=True: train SentencePiece BPE and wrap for HuggingFace #
    # ------------------------------------------------------------------ #
    if src_corpus is None or tgt_corpus is None:
        raise ValueError("shared_vocab=True requires src_corpus and tgt_corpus paths.")
    if output_dir is None:
        raise ValueError("shared_vocab=True requires output_dir.")

    return train_shared_bpe(
        src_corpus=src_corpus,
        tgt_corpus=tgt_corpus,
        output_dir=output_dir,
        vocab_size=shared_vocab_size,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
    )


def train_shared_bpe(
    src_corpus: str,
    tgt_corpus: str,
    output_dir: str,
    vocab_size: int = 40_000,
    src_lang: str = "src",
    tgt_lang: str = "tgt",
    character_coverage: float = 0.9995,
):
    """Train a SentencePiece BPE model on combined src+tgt monolingual data.

    The combined corpus file is written to *output_dir*/combined.txt.
    The trained model is saved as *output_dir*/spm.model and spm.vocab.

    Args:
        src_corpus: Path to the source-side monolingual corpus.
        tgt_corpus: Path to the target-side monolingual corpus.
        output_dir: Directory where the model and vocab are saved.
        vocab_size: Target vocabulary size (default: 40000).
        src_lang: Source language code (used for logging).
        tgt_lang: Target language code (used for logging).
        character_coverage: SentencePiece character_coverage parameter.
            Use 0.9995 for languages with large character sets (e.g. CJK);
            1.0 for Latin-script languages.

    Returns:
        A HuggingFace PreTrainedTokenizerFast wrapping the trained model.
    """
    try:
        import sentencepiece as spm
    except ImportError:
        raise ImportError(
            "sentencepiece not installed.  Install it with: pip install sentencepiece"
        )
    from transformers import PreTrainedTokenizerFast
    from tokenizers import SentencePieceBPETokenizer

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    combined_path = out_dir / "combined.txt"
    model_prefix = str(out_dir / "spm")
    model_path = out_dir / "spm.model"

    # Reuse existing model if already trained
    if model_path.exists():
        logger.info("Reusing existing SentencePiece model: %s", model_path)
    else:
        logger.info(
            "Building combined corpus from %s (src=%s) and %s (tgt=%s) ...",
            src_corpus,
            src_lang,
            tgt_corpus,
            tgt_lang,
        )
        _write_combined_corpus(src_corpus, tgt_corpus, combined_path)

        logger.info(
            "Training SentencePiece BPE (vocab_size=%d) ...", vocab_size
        )
        spm.SentencePieceTrainer.train(
            input=str(combined_path),
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=character_coverage,
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            pad_piece="[PAD]",
            unk_piece="[UNK]",
            bos_piece="[CLS]",
            eos_piece="[SEP]",
        )
        logger.info("Saved SentencePiece model to %s", model_path)

    # Wrap as HuggingFace tokenizer
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=None,
        sp_model_kwargs={"model_file": str(model_path)},
    )
    # Fallback: load via slow tokenizer wrapper if Fast fails
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        from transformers import XLMRobertaTokenizer
        logger.warning(
            "PreTrainedTokenizerFast init failed; falling back to XLMRobertaTokenizer"
        )
        tokenizer = XLMRobertaTokenizer(vocab_file=str(model_path))

    # Set special tokens
    tokenizer.pad_token = "[PAD]"
    tokenizer.unk_token = "[UNK]"
    tokenizer.cls_token = "[CLS]"
    tokenizer.sep_token = "[SEP]"
    tokenizer.mask_token = "[MASK]"

    logger.info(
        "Shared BPE tokenizer ready.  Vocab size: %d", tokenizer.vocab_size
    )
    return tokenizer


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _write_combined_corpus(
    src_path: str,
    tgt_path: str,
    out_path: Path,
) -> None:
    """Write src and tgt lines interleaved into a single combined corpus file."""
    src_lines = Path(src_path).read_text(encoding="utf-8").splitlines()
    tgt_lines = Path(tgt_path).read_text(encoding="utf-8").splitlines()
    logger.info(
        "Combining %d src lines + %d tgt lines → %s",
        len(src_lines),
        len(tgt_lines),
        out_path,
    )
    with out_path.open("w", encoding="utf-8") as fh:
        for line in src_lines:
            if line.strip():
                fh.write(line.strip() + "\n")
        for line in tgt_lines:
            if line.strip():
                fh.write(line.strip() + "\n")


def _verify_tokenizer(tokenizer, src_lang: str, tgt_lang: str) -> None:
    """Log a warning if a sample sentence encodes to all-[UNK] tokens."""
    _SAMPLE = {
        "mai": "राम बाजार गेला।",
        "bho": "हम लोग जाईं।",
        "mag": "हम बाजार गेलूं।",
        "hin": "वह बाजार गया।",
        "hi":  "वह बाजार गया।",
    }
    for lang in (src_lang, tgt_lang):
        sample = _SAMPLE.get(lang)
        if sample is None:
            continue
        ids = tokenizer.encode(sample, add_special_tokens=False)
        unk_id = tokenizer.unk_token_id
        if unk_id is not None and all(i == unk_id for i in ids):
            logger.warning(
                "Tokenizer produced all-[UNK] for lang=%s sample text.  "
                "Consider using a tokenizer with better coverage.",
                lang,
            )
        else:
            logger.debug(
                "Tokenizer OK for lang=%s: %d tokens for sample text.", lang, len(ids)
            )
