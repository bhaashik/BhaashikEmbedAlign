"""Lexicon evaluation metrics for bilingual-anchor experiments."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from bilingual_embeddings.lexicon.io import LexiconEntry


@dataclass(frozen=True)
class LexiconEvaluation:
    """Summary metrics for predicted lexicon candidates."""

    precision_at_k: dict[str, float]
    coverage: float
    mrr: float
    evaluated_sources: int
    gold_sources: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            **self.precision_at_k,
            "coverage": self.coverage,
            "mrr": self.mrr,
            "evaluated_sources": self.evaluated_sources,
            "gold_sources": self.gold_sources,
        }


def evaluate_lexicon(
    predicted: Iterable[LexiconEntry],
    gold: Iterable[LexiconEntry],
    *,
    k_values: Iterable[int] = (1, 5, 10),
) -> LexiconEvaluation:
    """Evaluate predicted lexicon entries against gold entries."""
    grouped_predictions: dict[str, list[LexiconEntry]] = defaultdict(list)
    for entry in predicted:
        grouped_predictions[entry.src_word].append(entry)
    for entries in grouped_predictions.values():
        entries.sort(key=lambda item: (-item.score, item.tgt_word))

    gold_targets: dict[str, set[str]] = defaultdict(set)
    for entry in gold:
        gold_targets[entry.src_word].add(entry.tgt_word)

    gold_sources = len(gold_targets)
    if gold_sources == 0:
        return LexiconEvaluation(
            precision_at_k={f"precision@{k}": 0.0 for k in k_values},
            coverage=0.0,
            mrr=0.0,
            evaluated_sources=0,
            gold_sources=0,
        )

    evaluated_sources = sum(1 for source in gold_targets if source in grouped_predictions)
    precision = {}
    for k in k_values:
        hits = 0
        for source, targets in gold_targets.items():
            top = grouped_predictions.get(source, [])[:k]
            if any(entry.tgt_word in targets for entry in top):
                hits += 1
        precision[f"precision@{k}"] = hits / gold_sources

    reciprocal_rank_sum = 0.0
    for source, targets in gold_targets.items():
        for rank, entry in enumerate(grouped_predictions.get(source, []), start=1):
            if entry.tgt_word in targets:
                reciprocal_rank_sum += 1.0 / rank
                break

    return LexiconEvaluation(
        precision_at_k=precision,
        coverage=evaluated_sources / gold_sources,
        mrr=reciprocal_rank_sum / gold_sources,
        evaluated_sources=evaluated_sources,
        gold_sources=gold_sources,
    )
