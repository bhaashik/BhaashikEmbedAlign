"""Trainer integration for lexical-anchor continued pretraining."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from bilingual_embeddings.pretrain.config import LexicalLossType
from bilingual_embeddings.pretrain.losses import LexicalAnchorPair, lexical_anchor_loss


def combine_mlm_and_lexical_loss(
    base_loss,
    embedding_table,
    anchor_pairs: Iterable[LexicalAnchorPair],
    *,
    lexical_loss_weight: float,
    lexical_loss_type: LexicalLossType = "cosine",
):
    """Add weighted lexical-anchor loss to a base MLM/TLM loss tensor."""
    pairs = list(anchor_pairs)
    if lexical_loss_weight <= 0.0 or not pairs:
        return base_loss
    anchor_loss = lexical_anchor_loss(
        embedding_table,
        pairs,
        loss_type=lexical_loss_type,
    )
    return base_loss + (float(lexical_loss_weight) * anchor_loss)


def make_lexical_mlm_trainer_class(trainer_base):
    """Create a Hugging Face Trainer subclass with lexical-anchor loss.

    The base class is injected so tests can use a lightweight fake Trainer and
    runtime code can pass ``transformers.Trainer`` without importing
    Transformers at package import time.
    """

    class LexicalMLMTrainer(trainer_base):
        def __init__(
            self,
            *args: Any,
            lexical_anchor_pairs: Iterable[LexicalAnchorPair],
            lexical_loss_weight: float,
            lexical_loss_type: LexicalLossType = "cosine",
            **kwargs: Any,
        ) -> None:
            super().__init__(*args, **kwargs)
            self.lexical_anchor_pairs = list(lexical_anchor_pairs)
            self.lexical_loss_weight = float(lexical_loss_weight)
            self.lexical_loss_type = lexical_loss_type

        def compute_loss(
            self,
            model,
            inputs,
            return_outputs: bool = False,
            **kwargs: Any,
        ):
            base_result = super().compute_loss(
                model,
                inputs,
                return_outputs=True,
                **kwargs,
            )
            if isinstance(base_result, tuple):
                base_loss, outputs = base_result
            else:
                base_loss, outputs = base_result, None

            embedding_module = model.get_input_embeddings()
            combined_loss = combine_mlm_and_lexical_loss(
                base_loss,
                embedding_module.weight,
                self.lexical_anchor_pairs,
                lexical_loss_weight=self.lexical_loss_weight,
                lexical_loss_type=self.lexical_loss_type,
            )
            return (combined_loss, outputs) if return_outputs else combined_loss

    return LexicalMLMTrainer


__all__ = [
    "combine_mlm_and_lexical_loss",
    "make_lexical_mlm_trainer_class",
]
