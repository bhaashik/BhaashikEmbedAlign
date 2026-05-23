"""Bilingual model initialization by merging two pretrained language models.

Takes two monolingual pretrained models (one per language) and produces a
single bilingual model whose vocabulary is the union of both tokenizers and
whose embedding matrix is initialized from both source models.  The result
can be used as the ``--base-model`` starting point for any downstream
training (DAPT, joint bilingual training, or Song et al. alignment).

Merge strategies
----------------
``src_base``
    The source model's transformer layers are kept intact.  Token embeddings
    for tokens that exist only in the target tokenizer are copied from the
    target model.  Shared tokens keep their source embedding.  This is the
    safest option when the two models have different architectures.

``average``
    Requires identical architectures.  Shared token embeddings are the
    elementwise average of source and target embeddings.  Transformer layer
    weights (attention, FFN, LayerNorm) are also averaged.

``tgt_extend``
    Symmetric counterpart of ``src_base``: target model is kept as the base;
    source-only token embeddings are copied from the source model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

logger = logging.getLogger(__name__)

MergeStrategy = Literal["src_base", "average", "tgt_extend"]


@dataclass
class BilingualizationConfig:
    """Configuration for merging two pretrained models into one bilingual model.

    Attributes:
        src_model: HuggingFace model ID (or local path) for the source language.
        tgt_model: HuggingFace model ID (or local path) for the target language.
        output_dir: Directory where the merged model and tokenizer are saved.
        strategy: How to combine weights; see module docstring.
        src_language: Human-readable source language name (for logging only).
        tgt_language: Human-readable target language name (for logging only).
        max_vocab_size: Cap on total merged vocabulary size.  None keeps all tokens.
        device: Torch device for loading models (``cpu`` is safe for merging).
    """

    src_model: str
    tgt_model: str
    output_dir: str
    strategy: MergeStrategy = "src_base"
    src_language: Optional[str] = None
    tgt_language: Optional[str] = None
    max_vocab_size: Optional[int] = None
    device: str = "cpu"

    def validate(self) -> None:
        if self.strategy not in {"src_base", "average", "tgt_extend"}:
            raise ValueError(f"Unknown merge strategy: {self.strategy!r}")
        if not self.src_model:
            raise ValueError("src_model is required")
        if not self.tgt_model:
            raise ValueError("tgt_model is required")
        if not self.output_dir:
            raise ValueError("output_dir is required")


class ModelMerger:
    """Merge two pretrained HuggingFace masked-LM models into a bilingual model.

    Usage::

        config = BilingualizationConfig(
            src_model="ai4bharat/IndicBERTv2-MLM-Sam-TLM",
            tgt_model="ai4bharat/IndicBERTv2-MLM-only",
            output_dir="models/merged/bho-hin",
            strategy="average",
        )
        merger = ModelMerger(config)
        merger.merge()
    """

    def __init__(self, config: BilingualizationConfig) -> None:
        config.validate()
        self.config = config

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def merge(self) -> str:
        """Run the merge and save the result.

        Returns:
            Absolute path to the output directory (usable as ``--base-model``).
        """
        try:
            import torch
            from transformers import AutoModelForMaskedLM, AutoTokenizer
        except ImportError:
            raise ImportError("transformers and torch are required: pip install transformers torch")

        cfg = self.config
        src_label = cfg.src_language or cfg.src_model.split("/")[-1]
        tgt_label = cfg.tgt_language or cfg.tgt_model.split("/")[-1]
        logger.info("Loading source model: %s (%s)", cfg.src_model, src_label)
        src_tok = AutoTokenizer.from_pretrained(cfg.src_model)
        src_model = AutoModelForMaskedLM.from_pretrained(cfg.src_model).to(cfg.device)

        logger.info("Loading target model: %s (%s)", cfg.tgt_model, tgt_label)
        tgt_tok = AutoTokenizer.from_pretrained(cfg.tgt_model)
        tgt_model = AutoModelForMaskedLM.from_pretrained(cfg.tgt_model).to(cfg.device)

        if cfg.strategy == "tgt_extend":
            base_tok, ext_tok = tgt_tok, src_tok
            base_model, ext_model = tgt_model, src_model
        else:
            base_tok, ext_tok = src_tok, tgt_tok
            base_model, ext_model = src_model, tgt_model

        merged_tok, new_tokens = self._build_merged_tokenizer(base_tok, ext_tok)

        logger.info(
            "Vocabulary sizes — base: %d, extension: %d, new tokens: %d, merged: %d",
            base_tok.vocab_size, ext_tok.vocab_size, len(new_tokens), len(merged_tok),
        )

        base_vocab = base_tok.get_vocab()
        ext_vocab = ext_tok.get_vocab()

        with torch.no_grad():
            merged_model = self._build_merged_model(
                base_model, ext_model, base_vocab, ext_vocab,
                merged_tok, new_tokens, cfg.strategy,
            )

        if cfg.strategy == "average":
            logger.info("Averaging transformer layer weights")
            merged_model = self._average_layers(merged_model, base_model, ext_model)

        output_path = Path(cfg.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        logger.info("Saving merged model to %s", output_path)
        merged_tok.save_pretrained(str(output_path))
        merged_model.save_pretrained(str(output_path))

        self._write_merge_metadata(output_path, len(merged_tok), new_tokens)
        return str(output_path.resolve())

    # ------------------------------------------------------------------ #
    # Internals                                                            #
    # ------------------------------------------------------------------ #

    def _build_merged_tokenizer(self, base_tok, ext_tok):
        """Return (merged_tokenizer, list_of_new_token_strings)."""
        base_vocab = set(base_tok.get_vocab())
        ext_vocab = set(ext_tok.get_vocab())
        new_tokens = sorted(ext_vocab - base_vocab)
        if self.config.max_vocab_size is not None:
            cap = self.config.max_vocab_size - len(base_vocab)
            new_tokens = new_tokens[:max(0, cap)]

        merged_tok = base_tok.__class__.from_pretrained(
            self.config.src_model if self.config.strategy != "tgt_extend" else self.config.tgt_model
        )
        if new_tokens:
            merged_tok.add_tokens(new_tokens)
        return merged_tok, new_tokens

    def _build_merged_model(self, base_model, ext_model, base_vocab, ext_vocab,
                            merged_tok, new_tokens, strategy):
        import torch
        merged_model = base_model.__class__(base_model.config)
        merged_model.load_state_dict(base_model.state_dict())
        merged_model.resize_token_embeddings(len(merged_tok))

        base_embed = base_model.get_input_embeddings().weight.data
        ext_embed = ext_model.get_input_embeddings().weight.data
        merged_embed = merged_model.get_input_embeddings().weight.data

        merged_embed[: len(base_vocab)] = base_embed

        if strategy == "average":
            shared = set(base_vocab) & set(ext_vocab)
            logger.info("Averaging embeddings for %d shared tokens", len(shared))
            for token in shared:
                b_id = base_vocab[token]
                e_id = ext_vocab[token]
                if e_id < ext_embed.size(0):
                    merged_embed[b_id] = 0.5 * base_embed[b_id] + 0.5 * ext_embed[e_id]

        for token in new_tokens:
            m_id = merged_tok.convert_tokens_to_ids(token)
            e_id = ext_vocab.get(token)
            if e_id is not None and e_id < ext_embed.size(0):
                merged_embed[m_id] = ext_embed[e_id]

        merged_model.get_input_embeddings().weight.data.copy_(merged_embed)

        if hasattr(merged_model, "get_output_embeddings"):
            out_embed = merged_model.get_output_embeddings()
            if out_embed is not None and out_embed is not merged_model.get_input_embeddings():
                out_embed.weight.data[:len(base_vocab)] = (
                    base_model.get_output_embeddings().weight.data
                    if base_model.get_output_embeddings() is not None
                    else base_embed
                )

        return merged_model

    def _average_layers(self, merged_model, base_model, ext_model):
        """Average all non-embedding parameters between base and ext models."""
        import torch
        base_state = base_model.state_dict()
        ext_state = ext_model.state_dict()
        merged_state = merged_model.state_dict()

        embed_keys = {
            k for k in base_state
            if "embedding" in k.lower() or "embed_tokens" in k.lower()
        }
        for key in base_state:
            if key in embed_keys or key not in ext_state:
                continue
            b = base_state[key]
            e = ext_state[key]
            if b.shape == e.shape:
                merged_state[key] = 0.5 * b + 0.5 * e
            else:
                logger.warning(
                    "Shape mismatch for key %s (%s vs %s); keeping base",
                    key, b.shape, e.shape,
                )

        merged_model.load_state_dict(merged_state, strict=False)
        return merged_model

    def _write_merge_metadata(self, output_path: Path, vocab_size: int, new_tokens) -> None:
        import json
        meta = {
            "src_model": self.config.src_model,
            "tgt_model": self.config.tgt_model,
            "strategy": self.config.strategy,
            "merged_vocab_size": vocab_size,
            "new_tokens_added": len(new_tokens),
        }
        (output_path / "merge_metadata.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
