"""Lexical losses for low-resource continued pretraining.

The functions here are model-agnostic utilities used by the later custom
training loop. They intentionally avoid importing PyTorch at module import
time so package and namespace imports remain lightweight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Protocol

from bilingual_embeddings.indic.languages import canonical_code
from bilingual_embeddings.lexicon.io import LexiconEntry

LexicalLossType = Literal["cosine", "mse"]


class TokenIdTokenizer(Protocol):
    """Minimal tokenizer protocol for lexicon-to-token-id conversion."""

    unk_token_id: int | None

    def convert_tokens_to_ids(self, tokens):
        ...


@dataclass(frozen=True)
class LexicalAnchorPair:
    """One token-id lexical anchor derived from a lexicon entry."""

    src_token_id: int
    tgt_token_id: int
    score: float
    src_word: str
    tgt_word: str


def _resolve_token_id(tokenizer: TokenIdTokenizer, token: str) -> int | None:
    candidates = (token, f"##{token}")
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for candidate in candidates:
        token_id = tokenizer.convert_tokens_to_ids(candidate)
        if isinstance(token_id, list):
            token_id = token_id[0] if token_id else None
        if token_id is None:
            continue
        token_id = int(token_id)
        if token_id < 0:
            continue
        if unk_id is not None and token_id == int(unk_id):
            continue
        return token_id
    return None


def build_lexical_anchor_pairs(
    entries: Iterable[LexiconEntry],
    tokenizer: TokenIdTokenizer,
    *,
    src_lang: str | None = None,
    tgt_lang: str | None = None,
    min_score: float = 0.0,
    max_pairs: int | None = None,
) -> list[LexicalAnchorPair]:
    """Convert lexicon entries into token-id anchor pairs.

    Entries are skipped when either side cannot be resolved to a non-UNK token.
    This first implementation is word-token based; multi-piece anchor expansion
    belongs in the later Hugging Face integration step.
    """
    src_code = canonical_code(src_lang) if src_lang else None
    tgt_code = canonical_code(tgt_lang) if tgt_lang else None
    pairs: list[LexicalAnchorPair] = []

    for entry in entries:
        if src_code and entry.src_lang != src_code:
            continue
        if tgt_code and entry.tgt_lang != tgt_code:
            continue
        if entry.score < min_score:
            continue

        src_id = _resolve_token_id(tokenizer, entry.src_word)
        tgt_id = _resolve_token_id(tokenizer, entry.tgt_word)
        if src_id is None or tgt_id is None:
            continue

        pairs.append(
            LexicalAnchorPair(
                src_token_id=src_id,
                tgt_token_id=tgt_id,
                score=float(entry.score),
                src_word=entry.src_word,
                tgt_word=entry.tgt_word,
            )
        )
        if max_pairs is not None and len(pairs) >= max_pairs:
            break

    return pairs


def lexical_anchor_loss(
    embeddings,
    anchor_pairs: Iterable[LexicalAnchorPair],
    *,
    loss_type: LexicalLossType = "cosine",
    weighted: bool = True,
):
    """Compute lexical anchor loss over an embedding table.

    Args:
        embeddings: Tensor-like embedding table of shape ``(vocab, dim)``.
        anchor_pairs: Token-id pairs produced by :func:`build_lexical_anchor_pairs`.
        loss_type: ``cosine`` minimizes ``1 - cosine_similarity``; ``mse``
            minimizes squared distance.
        weighted: If True, multiply each pair loss by the lexicon score.

    Returns:
        Scalar torch tensor on the same device as ``embeddings``.
    """
    import torch
    import torch.nn.functional as functional

    pairs = list(anchor_pairs)
    if not pairs:
        return torch.zeros((), dtype=embeddings.dtype, device=embeddings.device)
    if loss_type not in {"cosine", "mse"}:
        raise ValueError(f"Unknown lexical loss type: {loss_type!r}")

    src_ids = torch.tensor([pair.src_token_id for pair in pairs], dtype=torch.long, device=embeddings.device)
    tgt_ids = torch.tensor([pair.tgt_token_id for pair in pairs], dtype=torch.long, device=embeddings.device)
    src = embeddings.index_select(0, src_ids)
    tgt = embeddings.index_select(0, tgt_ids)

    if loss_type == "cosine":
        per_pair = 1.0 - functional.cosine_similarity(src, tgt, dim=-1)
    else:
        per_pair = functional.mse_loss(src, tgt, reduction="none").mean(dim=-1)

    if weighted:
        weights = torch.tensor([pair.score for pair in pairs], dtype=embeddings.dtype, device=embeddings.device)
        return (per_pair * weights).sum() / weights.sum().clamp(min=1e-12)
    return per_pair.mean()
