"""Tokenizer extension helpers that avoid importing transformer libraries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

from bilingual_embeddings.vocab.token_selection import TokenCandidate


class AddTokensTokenizer(Protocol):
    """Minimal tokenizer protocol used by this module."""

    def add_tokens(self, new_tokens: list[str]) -> int:
        ...


@dataclass(frozen=True)
class TokenizerExtensionPlan:
    """A deterministic plan for adding tokens to a tokenizer."""

    tokens: tuple[str, ...]
    language: str

    @classmethod
    def from_candidates(cls, candidates: Iterable[TokenCandidate]) -> "TokenizerExtensionPlan":
        items = list(candidates)
        language = items[0].language if items else "und"
        return cls(tokens=tuple(candidate.token for candidate in items), language=language)


def apply_extension_plan(tokenizer: AddTokensTokenizer, plan: TokenizerExtensionPlan) -> int:
    """Apply a token extension plan to any tokenizer exposing ``add_tokens``."""
    if not plan.tokens:
        return 0
    return tokenizer.add_tokens(list(plan.tokens))
