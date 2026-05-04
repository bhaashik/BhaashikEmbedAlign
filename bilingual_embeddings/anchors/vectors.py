"""Lightweight text-vector I/O for anchor mining."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List
import hashlib

import numpy as np


@dataclass(frozen=True)
class VectorStore:
    """Word-vector table with deterministic lookup."""

    words: List[str]
    vectors: np.ndarray

    def __post_init__(self) -> None:
        if self.vectors.ndim != 2:
            raise ValueError("vectors must be a 2D array")
        if len(self.words) != self.vectors.shape[0]:
            raise ValueError("words and vectors must have the same length")
        if len(set(self.words)) != len(self.words):
            raise ValueError("duplicate words are not supported")

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def index(self) -> dict[str, int]:
        return {word: idx for idx, word in enumerate(self.words)}

    def get(self, word: str) -> np.ndarray | None:
        idx = self.index().get(word)
        if idx is None:
            return None
        return self.vectors[idx]

    def normalized_vectors(self) -> np.ndarray:
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return self.vectors / norms


def read_text_vectors(path: str | Path) -> VectorStore:
    """Read word vectors from UTF-8 text.

    Supports both plain ``word value value`` lines and word2vec-style files with
    a first-line ``count dimension`` header.
    """
    input_path = Path(path)
    words: List[str] = []
    rows: List[List[float]] = []

    with input_path.open("r", encoding="utf-8") as handle:
        first = handle.readline()
        parts = first.strip().split()
        has_header = len(parts) == 2 and all(part.isdigit() for part in parts)
        if not has_header and parts:
            words.append(parts[0])
            rows.append([float(value) for value in parts[1:]])

        for line in handle:
            fields = line.strip().split()
            if not fields:
                continue
            words.append(fields[0])
            rows.append([float(value) for value in fields[1:]])

    if not rows:
        raise ValueError(f"No vectors found in {input_path}")
    dim = len(rows[0])
    if dim == 0:
        raise ValueError("Vector dimension must be > 0")
    if any(len(row) != dim for row in rows):
        raise ValueError("All vectors must have the same dimension")
    return VectorStore(words=words, vectors=np.asarray(rows, dtype=np.float32))


def write_text_vectors(store: VectorStore, path: str | Path, *, include_header: bool = True) -> None:
    """Write vectors in word2vec-compatible UTF-8 text format."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        if include_header:
            handle.write(f"{len(store.words)} {store.dim}\n")
        for word, vector in zip(store.words, store.vectors):
            values = " ".join(f"{float(value):.8f}" for value in vector)
            handle.write(f"{word} {values}\n")


def train_hashed_subword_vectors(
    corpus_path: str | Path,
    *,
    dim: int = 100,
    min_count: int = 1,
    seed: int = 42,
) -> VectorStore:
    """Create deterministic hashed subword vectors from a corpus.

    This is a lightweight fallback for tests and CPU smoke runs. It is not a
    replacement for fastText quality, but it provides the planned
    ``train-fasttext`` workflow without making fastText a hard dependency.
    """
    from collections import Counter

    if dim < 1:
        raise ValueError("dim must be >= 1")
    counts: Counter[str] = Counter()
    for line in Path(corpus_path).read_text(encoding="utf-8").splitlines():
        counts.update(word for word in line.split() if word)

    words = sorted(word for word, count in counts.items() if count >= min_count)
    vectors = np.zeros((len(words), dim), dtype=np.float32)
    for row, word in enumerate(words):
        digest = hashlib.sha256(f"{seed}:{word}".encode("utf-8")).digest()
        values = []
        while len(values) < dim:
            for byte in digest:
                values.append((byte / 127.5) - 1.0)
                if len(values) == dim:
                    break
            digest = hashlib.sha256(digest).digest()
        vector = np.asarray(values, dtype=np.float32)
        norm = np.linalg.norm(vector)
        vectors[row] = vector if norm == 0.0 else vector / norm
    return VectorStore(words=words, vectors=vectors)
