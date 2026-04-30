"""Merge and filter seed lexicons."""

from __future__ import annotations

from typing import Iterable, List

from bilingual_embeddings.lexicon.io import LexiconEntry


def merge_lexicons(entries: Iterable[LexiconEntry]) -> List[LexiconEntry]:
    """Merge duplicate entries, keeping max score and combined provenance."""
    merged: dict[tuple[str, str, str, str], LexiconEntry] = {}

    for entry in entries:
        existing = merged.get(entry.key)
        if existing is None:
            merged[entry.key] = entry
            continue

        sources = sorted(set(existing.source.split("+")) | set(entry.source.split("+")))
        metadata = dict(existing.metadata)
        metadata.update(entry.metadata)
        metadata["merged"] = True
        metadata["scores"] = sorted(
            [float(existing.score), float(entry.score)],
            reverse=True,
        )
        merged[entry.key] = LexiconEntry(
            src_word=entry.src_word,
            tgt_word=entry.tgt_word,
            score=max(existing.score, entry.score),
            src_lang=entry.src_lang,
            tgt_lang=entry.tgt_lang,
            source="+".join(sources),
            metadata=metadata,
        )

    return sorted(merged.values(), key=lambda item: (-item.score, item.src_word, item.tgt_word))


def filter_lexicon(
    entries: Iterable[LexiconEntry],
    *,
    min_score: float = 0.0,
    max_pairs: int | None = None,
) -> List[LexiconEntry]:
    """Filter lexicon entries by score and optional top-N limit."""
    filtered = [entry for entry in entries if entry.score >= min_score]
    filtered.sort(key=lambda item: (-item.score, item.src_word, item.tgt_word))
    if max_pairs is not None:
        return filtered[:max_pairs]
    return filtered
