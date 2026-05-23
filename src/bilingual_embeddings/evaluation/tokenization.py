"""Tokenizer coverage metrics for low-resource Indic experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class TokenizationMetrics:
    """Aggregate tokenization coverage metrics."""

    words: int
    subwords: int
    unk_words: int
    fertility: float
    unk_rate: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "words": self.words,
            "subwords": self.subwords,
            "unk_words": self.unk_words,
            "fertility": self.fertility,
            "unk_rate": self.unk_rate,
        }


def whitespace_words(lines: Iterable[str]) -> list[str]:
    """Return non-empty whitespace-delimited words from lines."""
    return [word for line in lines for word in line.strip().split() if word]


def evaluate_tokenization(
    tokenizer,
    lines: Iterable[str],
    *,
    unk_token: str | None = None,
) -> TokenizationMetrics:
    """Compute fertility and unknown-token rate for a tokenizer-like object."""
    words = whitespace_words(lines)
    unknown = unk_token if unk_token is not None else getattr(tokenizer, "unk_token", "[UNK]")
    subword_count = 0
    unk_words = 0
    for word in words:
        if hasattr(tokenizer, "tokenize"):
            pieces = tokenizer.tokenize(word)
        else:
            pieces = tokenizer(word)
        pieces = list(pieces)
        if not pieces:
            pieces = [unknown]
        subword_count += len(pieces)
        if any(piece == unknown for piece in pieces):
            unk_words += 1

    total_words = len(words)
    return TokenizationMetrics(
        words=total_words,
        subwords=subword_count,
        unk_words=unk_words,
        fertility=(subword_count / total_words) if total_words else 0.0,
        unk_rate=(unk_words / total_words) if total_words else 0.0,
    )


def evaluate_tokenization_file(tokenizer, path: str | Path) -> TokenizationMetrics:
    """Evaluate tokenization coverage for a UTF-8 text file."""
    return evaluate_tokenization(
        tokenizer,
        Path(path).read_text(encoding="utf-8").splitlines(),
    )
