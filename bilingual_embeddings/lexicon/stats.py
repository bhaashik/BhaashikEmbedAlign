"""Seed lexicon statistics."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from bilingual_embeddings.lexicon.io import LexiconEntry


def lexicon_stats(entries: Iterable[LexiconEntry]) -> dict[str, object]:
    """Compute compact lexicon statistics for CLI output and reports."""
    items = list(entries)
    src_words = {entry.src_word for entry in items}
    tgt_words = {entry.tgt_word for entry in items}
    pair_counts = Counter((entry.src_lang, entry.tgt_lang) for entry in items)
    source_counts = Counter(entry.source for entry in items)
    scores = [entry.score for entry in items]

    return {
        "entries": len(items),
        "source_vocabulary": len(src_words),
        "target_vocabulary": len(tgt_words),
        "language_pairs": {f"{src}-{tgt}": count for (src, tgt), count in sorted(pair_counts.items())},
        "sources": dict(sorted(source_counts.items())),
        "min_score": min(scores) if scores else 0.0,
        "max_score": max(scores) if scores else 0.0,
        "mean_score": sum(scores) / len(scores) if scores else 0.0,
    }
