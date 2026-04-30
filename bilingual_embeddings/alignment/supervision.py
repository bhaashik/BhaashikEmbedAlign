"""Lexical supervision losses for dedicated alignment fine-tuning."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from bilingual_embeddings.pretrain.losses import LexicalAnchorPair


def lexical_alignment_loss(
    alpha,
    source_token_ids,
    target_token_ids,
    anchor_pairs: Iterable[LexicalAnchorPair],
    *,
    source_padding_mask=None,
    target_padding_mask=None,
    eps: float = 1e-8,
):
    """Encourage lexicon-linked target tokens to attend to source tokens.

    Args:
        alpha: Alignment probabilities with shape ``(batch, target, source)``.
        source_token_ids: Source token IDs with shape ``(batch, source)``.
        target_token_ids: Target token IDs with shape ``(batch, target)``.
        anchor_pairs: Token-ID lexicon pairs where ``src_token_id`` aligns to
            ``tgt_token_id``.
        source_padding_mask: Optional bool mask with shape ``(batch, source)``.
        target_padding_mask: Optional bool mask with shape ``(batch, target)``.
        eps: Numerical floor for log loss.

    Returns:
        Scalar torch tensor. Returns zero when no lexical anchors match a batch.
    """
    import torch

    anchor_map: dict[int, dict[int, float]] = defaultdict(dict)
    for pair in anchor_pairs:
        current = anchor_map[pair.tgt_token_id].get(pair.src_token_id, 0.0)
        anchor_map[pair.tgt_token_id][pair.src_token_id] = max(current, float(pair.score))

    if not anchor_map:
        return torch.zeros((), dtype=alpha.dtype, device=alpha.device)

    losses = []
    weights = []
    batch_size, target_len, _source_len = alpha.shape

    for batch_idx in range(batch_size):
        for target_idx in range(target_len):
            if target_padding_mask is not None and bool(target_padding_mask[batch_idx, target_idx]):
                continue
            target_id = int(target_token_ids[batch_idx, target_idx])
            source_weights = anchor_map.get(target_id)
            if not source_weights:
                continue

            source_mask = torch.zeros_like(source_token_ids[batch_idx], dtype=torch.bool)
            weight = 0.0
            for source_id, pair_weight in source_weights.items():
                matches = source_token_ids[batch_idx].eq(source_id)
                source_mask = source_mask | matches
                if bool(matches.any()):
                    weight = max(weight, pair_weight)

            if source_padding_mask is not None:
                source_mask = source_mask & ~source_padding_mask[batch_idx]
            if not bool(source_mask.any()):
                continue

            mass = alpha[batch_idx, target_idx].masked_select(source_mask).sum()
            losses.append(-torch.log(mass.clamp_min(eps)))
            weights.append(weight or 1.0)

    if not losses:
        return torch.zeros((), dtype=alpha.dtype, device=alpha.device)

    loss_tensor = torch.stack(losses)
    weight_tensor = torch.tensor(weights, dtype=alpha.dtype, device=alpha.device)
    return (loss_tensor * weight_tensor).sum() / weight_tensor.sum().clamp(min=eps)


__all__ = ["lexical_alignment_loss"]
