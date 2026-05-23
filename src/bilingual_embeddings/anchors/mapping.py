"""Supervised anchor mapping and nearest-neighbor mining."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import numpy as np

from bilingual_embeddings.indic.languages import canonical_code
from bilingual_embeddings.lexicon.io import LexiconEntry
from bilingual_embeddings.anchors.vectors import VectorStore


@dataclass(frozen=True)
class AnchorMapping:
    """Orthogonal mapping learned from seed lexicon anchors."""

    matrix: np.ndarray
    source_mean: np.ndarray
    target_mean: np.ndarray
    src_lang: str
    tgt_lang: str
    seed_pairs: int

    def map_vectors(self, vectors: np.ndarray) -> np.ndarray:
        return (vectors - self.source_mean) @ self.matrix + self.target_mean

    def save(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_path,
            matrix=self.matrix,
            source_mean=self.source_mean,
            target_mean=self.target_mean,
            src_lang=self.src_lang,
            tgt_lang=self.tgt_lang,
            seed_pairs=self.seed_pairs,
        )

    @classmethod
    def load(cls, path: str | Path) -> "AnchorMapping":
        data = np.load(path, allow_pickle=False)
        return cls(
            matrix=data["matrix"],
            source_mean=data["source_mean"],
            target_mean=data["target_mean"],
            src_lang=str(data["src_lang"]),
            tgt_lang=str(data["tgt_lang"]),
            seed_pairs=int(data["seed_pairs"]),
        )


def build_anchor_mapping(
    source_vectors: VectorStore,
    target_vectors: VectorStore,
    lexicon: Iterable[LexiconEntry],
    *,
    src_lang: str,
    tgt_lang: str,
    min_pairs: int = 2,
) -> AnchorMapping:
    """Learn an orthogonal mapping from lexicon entries present in both vector stores."""
    src_code = canonical_code(src_lang)
    tgt_code = canonical_code(tgt_lang)
    src_index = source_vectors.index()
    tgt_index = target_vectors.index()
    src_rows: List[np.ndarray] = []
    tgt_rows: List[np.ndarray] = []
    seen: set[tuple[str, str]] = set()

    for entry in lexicon:
        if entry.src_lang != src_code or entry.tgt_lang != tgt_code:
            continue
        if entry.src_word not in src_index or entry.tgt_word not in tgt_index:
            continue
        key = (entry.src_word, entry.tgt_word)
        if key in seen:
            continue
        seen.add(key)
        src_rows.append(source_vectors.vectors[src_index[entry.src_word]])
        tgt_rows.append(target_vectors.vectors[tgt_index[entry.tgt_word]])

    if len(src_rows) < min_pairs:
        raise ValueError(f"Need at least {min_pairs} usable seed pairs; found {len(src_rows)}")

    src_matrix = np.asarray(src_rows, dtype=np.float32)
    tgt_matrix = np.asarray(tgt_rows, dtype=np.float32)
    source_mean = src_matrix.mean(axis=0)
    target_mean = tgt_matrix.mean(axis=0)
    src_centered = src_matrix - source_mean
    tgt_centered = tgt_matrix - target_mean
    u, _, vt = np.linalg.svd(src_centered.T @ tgt_centered)
    matrix = u @ vt
    return AnchorMapping(
        matrix=matrix.astype(np.float32),
        source_mean=source_mean.astype(np.float32),
        target_mean=target_mean.astype(np.float32),
        src_lang=src_code,
        tgt_lang=tgt_code,
        seed_pairs=len(src_rows),
    )


def mine_anchors(
    source_vectors: VectorStore,
    target_vectors: VectorStore,
    mapping: AnchorMapping,
    *,
    top_k: int = 1,
    min_score: float = 0.0,
    source_name: str = "anchors",
) -> List[LexiconEntry]:
    """Mine nearest-neighbor anchors after mapping source vectors into target space."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    mapped = mapping.map_vectors(source_vectors.vectors)
    mapped_norms = np.linalg.norm(mapped, axis=1, keepdims=True)
    mapped_norms[mapped_norms == 0.0] = 1.0
    mapped = mapped / mapped_norms
    target_norm = target_vectors.normalized_vectors()
    similarities = mapped @ target_norm.T

    entries: List[LexiconEntry] = []
    for src_idx, src_word in enumerate(source_vectors.words):
        row = similarities[src_idx]
        candidate_indices = np.argsort(-row)[:top_k]
        for rank, tgt_idx in enumerate(candidate_indices, start=1):
            score = float(row[tgt_idx])
            if score < min_score:
                continue
            entries.append(
                LexiconEntry(
                    src_word=src_word,
                    tgt_word=target_vectors.words[int(tgt_idx)],
                    score=score,
                    src_lang=mapping.src_lang,
                    tgt_lang=mapping.tgt_lang,
                    source=source_name,
                    metadata={"rank": rank, "seed_pairs": mapping.seed_pairs},
                )
            )

    entries.sort(key=lambda item: (-item.score, item.src_word, item.tgt_word))
    return entries
