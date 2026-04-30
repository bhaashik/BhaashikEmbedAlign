"""Model-agnostic embedding initialization for added tokenizer tokens."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from difflib import SequenceMatcher
import json
from typing import Iterable, List, Mapping, Sequence

import numpy as np

from bilingual_embeddings.anchors.vectors import VectorStore, read_text_vectors
from bilingual_embeddings.lexicon.io import LexiconEntry, read_lexicon
from bilingual_embeddings.vocab.token_selection import TokenCandidate, read_token_candidates


@dataclass(frozen=True)
class TransplantConfig:
    """Options for initializing added-token embeddings."""

    min_neighbor_similarity: float = 0.72
    random_seed: int = 42
    random_scale: float = 0.02
    use_average_fallback: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_neighbor_similarity <= 1.0:
            raise ValueError("min_neighbor_similarity must be in [0, 1]")
        if self.random_scale < 0:
            raise ValueError("random_scale must be non-negative")


@dataclass(frozen=True)
class TransplantRecord:
    """Metadata for one initialized token."""

    token: str
    source: str
    source_token: str | None
    score: float


@dataclass(frozen=True)
class TransplantResult:
    """Initialized embeddings for a tokenizer-extension plan."""

    tokens: tuple[str, ...]
    vectors: np.ndarray
    records: tuple[TransplantRecord, ...]

    def save(self, output_npz: str | Path, metadata_json: str | Path | None = None) -> None:
        """Save vectors and metadata."""
        output_path = Path(output_npz)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(output_path, tokens=np.asarray(self.tokens), vectors=self.vectors)
        if metadata_json is not None:
            metadata_path = Path(metadata_json)
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            metadata_path.write_text(
                json.dumps(
                    [
                        {
                            "token": record.token,
                            "source": record.source,
                            "source_token": record.source_token,
                            "score": record.score,
                        }
                        for record in self.records
                    ],
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )


def _candidate_tokens(candidates: Iterable[TokenCandidate] | Iterable[str]) -> List[str]:
    tokens: List[str] = []
    for item in candidates:
        token = item.token if isinstance(item, TokenCandidate) else str(item)
        if token and token not in tokens:
            tokens.append(token)
    return tokens


def _build_lexicon_lookup(entries: Iterable[LexiconEntry]) -> Mapping[str, list[str]]:
    lookup: dict[str, list[str]] = {}
    for entry in entries:
        lookup.setdefault(entry.src_word, []).append(entry.tgt_word)
        lookup.setdefault(entry.tgt_word, []).append(entry.src_word)
    return lookup


def _best_string_neighbor(token: str, existing_words: Sequence[str]) -> tuple[str | None, float]:
    best_word: str | None = None
    best_score = 0.0
    for word in existing_words:
        normalized = word[2:] if word.startswith("##") else word
        score = SequenceMatcher(None, token, normalized).ratio()
        if score > best_score:
            best_word = word
            best_score = score
    return best_word, best_score


def initialize_added_embeddings(
    candidates: Iterable[TokenCandidate] | Iterable[str],
    existing_vectors: VectorStore,
    *,
    lexicon_entries: Iterable[LexiconEntry] = (),
    config: TransplantConfig | None = None,
) -> TransplantResult:
    """Initialize vectors for added tokens using deterministic fallbacks.

    Strategy order:
    1. exact existing token or WordPiece-style ``##token`` match,
    2. lexicon-linked token present in the existing vectors,
    3. closest string neighbor above the configured threshold,
    4. average existing embedding or deterministic random vector.
    """
    cfg = config or TransplantConfig()
    tokens = _candidate_tokens(candidates)
    index = existing_vectors.index()
    words = existing_vectors.words
    lexicon_lookup = _build_lexicon_lookup(lexicon_entries)
    average = existing_vectors.vectors.mean(axis=0)
    rng = np.random.default_rng(cfg.random_seed)
    vectors: List[np.ndarray] = []
    records: List[TransplantRecord] = []

    for token in tokens:
        vector: np.ndarray
        source = "average" if cfg.use_average_fallback else "random"
        source_token: str | None = None
        score = 0.0

        exact = token if token in index else f"##{token}" if f"##{token}" in index else None
        if exact is not None:
            vector = existing_vectors.vectors[index[exact]]
            source = "exact"
            source_token = exact
            score = 1.0
        else:
            lex_match = next((linked for linked in lexicon_lookup.get(token, []) if linked in index), None)
            if lex_match is not None:
                vector = existing_vectors.vectors[index[lex_match]]
                source = "lexicon"
                source_token = lex_match
                score = 1.0
            else:
                neighbor, neighbor_score = _best_string_neighbor(token, words)
                if neighbor is not None and neighbor_score >= cfg.min_neighbor_similarity:
                    vector = existing_vectors.vectors[index[neighbor]]
                    source = "neighbor"
                    source_token = neighbor
                    score = float(neighbor_score)
                elif cfg.use_average_fallback:
                    vector = average
                else:
                    vector = rng.normal(0.0, cfg.random_scale, size=existing_vectors.dim)

        vectors.append(np.asarray(vector, dtype=np.float32))
        records.append(
            TransplantRecord(
                token=token,
                source=source,
                source_token=source_token,
                score=score,
            )
        )

    if vectors:
        matrix = np.vstack(vectors).astype(np.float32)
    else:
        matrix = np.empty((0, existing_vectors.dim), dtype=np.float32)
    return TransplantResult(tokens=tuple(tokens), vectors=matrix, records=tuple(records))


def initialize_added_embeddings_from_files(
    candidates_path: str | Path,
    existing_vectors_path: str | Path,
    *,
    lexicon_paths: Sequence[str | Path] = (),
    config: TransplantConfig | None = None,
) -> TransplantResult:
    """Load candidates/vectors/lexicons from files and initialize embeddings."""
    entries: List[LexiconEntry] = []
    for path in lexicon_paths:
        entries.extend(read_lexicon(path))
    return initialize_added_embeddings(
        read_token_candidates(candidates_path),
        read_text_vectors(existing_vectors_path),
        lexicon_entries=entries,
        config=config,
    )
