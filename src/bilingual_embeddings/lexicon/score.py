"""Deterministic seed-lexicon rescoring utilities."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Iterable, List

from bilingual_embeddings.lexicon.io import LexiconEntry


def normalized_edit_similarity(source: str, target: str) -> float:
    """Return a simple character-level similarity in ``[0, 1]``."""
    if not source and not target:
        return 1.0
    if not source or not target:
        return 0.0
    return float(SequenceMatcher(a=source, b=target).ratio())


def score_lexicon_entries(
    entries: Iterable[LexiconEntry],
    *,
    frequency_weight: float = 0.5,
    edit_weight: float = 0.5,
    source_name: str = "scored",
) -> List[LexiconEntry]:
    """Rescore entries using existing score/frequency and edit similarity.

    The input score is treated as the frequency/alignment-confidence component.
    This keeps the scorer deterministic and dependency-free while providing the
    planned hook for richer scorers later.
    """
    if frequency_weight < 0.0 or edit_weight < 0.0:
        raise ValueError("score weights must be non-negative")
    total_weight = frequency_weight + edit_weight
    if total_weight <= 0.0:
        raise ValueError("at least one score weight must be positive")

    rescored: List[LexiconEntry] = []
    for entry in entries:
        edit_score = normalized_edit_similarity(entry.src_word, entry.tgt_word)
        combined = (
            (frequency_weight * float(entry.score)) + (edit_weight * edit_score)
        ) / total_weight
        metadata = dict(entry.metadata)
        metadata.update(
            {
                "previous_score": float(entry.score),
                "edit_similarity": edit_score,
                "frequency_weight": frequency_weight,
                "edit_weight": edit_weight,
            }
        )
        rescored.append(
            LexiconEntry(
                src_word=entry.src_word,
                tgt_word=entry.tgt_word,
                score=combined,
                src_lang=entry.src_lang,
                tgt_lang=entry.tgt_lang,
                source=source_name,
                metadata=metadata,
            )
        )

    rescored.sort(key=lambda item: (-item.score, item.src_word, item.tgt_word))
    return rescored
