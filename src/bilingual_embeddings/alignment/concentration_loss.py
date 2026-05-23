"""Concentration loss for the dedicated alignment layer.

Implements the regularization term from Song et al. (2020) "Towards Better
Word Alignment in Transformer", Section III-C, Equation (6).

The goal is to encourage the alignment distribution alpha to be *peaked*
(concentrated on a few source positions) rather than uniform.  We achieve
this by minimizing the Shannon entropy of each row of alpha:

    L_conc = (1/N) * sum_t H(alpha_t)
           = (1/N) * sum_t sum_i  -alpha_{it} * log(alpha_{it})

Properties:
  - Peaked distribution (all mass on one source position): H → 0  (minimum)
  - Uniform distribution (mass spread over all S positions): H → log(S) (maximum)
  - Minimizing L_conc pushes toward peaked (low-entropy) distributions ✓

Note on paper notation: Song et al. write L_conc = sum alpha*log(alpha),
which equals -H (negative entropy).  Minimizing -H would push toward
*uniform* distributions, the opposite of the stated goal.  We therefore
implement the positive-entropy form (+H), consistent with how concentration
regularization is applied in the CIF and related alignment literature.
The sign of the weighting term (+ lambda_conc * L_conc in the combined loss)
remains the same as in the paper.

The combined training loss is:

    L = L_word_pred + lambda_conc * L_conc

where L_word_pred is the standard NMT cross-entropy loss and lambda_conc
is a weighting hyper-parameter (paper default: 0.1).
"""

from __future__ import annotations

from typing import Optional

import torch


def concentration_loss(
    alpha: torch.Tensor,
    padding_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute the concentration (positive-entropy) regularization loss.

    Minimizing this loss encourages sharper, less ambiguous alignment
    distributions: each target word attends strongly to a small number
    of source positions rather than spreading weight uniformly.

    Args:
        alpha: Soft alignment weights of shape (B, T, S) where B is batch
            size, T is target sequence length, S is source sequence length.
            Each row alpha[b, t, :] should sum to 1 (i.e. softmax output).
        padding_mask: Boolean tensor of shape (B, T).  Positions where
            padding_mask is True are excluded from the loss computation.
            Typically this marks decoder padding positions.

    Returns:
        Scalar mean concentration loss (Shannon entropy H(alpha), averaged
        over non-padding (batch, target-position) pairs).
        Range: [0, log(S)].  Lower is better (more concentrated).
    """
    eps = 1e-9
    # entropy[b, t] = H(alpha[b, t, :]) = -sum_i alpha*log(alpha)
    # Peaked → 0 (minimum); Uniform → log(S) (maximum)
    entropy = -(alpha * torch.log(alpha + eps)).sum(dim=-1)  # (B, T)

    if padding_mask is not None:
        entropy = entropy.masked_fill(padding_mask, 0.0)
        n_valid = (~padding_mask).float().sum()
    else:
        n_valid = torch.tensor(
            float(alpha.shape[0] * alpha.shape[1]),
            device=alpha.device,
        )

    return entropy.sum() / n_valid.clamp(min=1.0)
