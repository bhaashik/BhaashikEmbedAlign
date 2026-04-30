"""Alignment evaluation metrics.

The implementation follows the standard sure/possible formulation:

``AER = 1 - (|A intersect S| + |A intersect P|) / (|A| + |S|)``

where ``A`` is the predicted alignment set, ``S`` is the sure gold set, and
``P`` is the possible gold set. ``P`` is treated as including ``S``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

AlignmentSet = set[tuple[int, int]]


@dataclass(frozen=True)
class AlignmentMetrics:
    """Aggregate alignment evaluation metrics."""

    aer: float
    precision: float
    recall: float
    f1: float
    predicted: int
    sure: int
    possible: int
    correct_sure: int
    correct_possible: int
    sentences: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def parse_pharaoh_alignment_line(line: str) -> AlignmentSet:
    """Parse a Pharaoh alignment line such as ``0-0 1-2``."""
    pairs: AlignmentSet = set()
    for item in line.split():
        if "-" not in item:
            raise ValueError(f"Invalid Pharaoh alignment item: {item!r}")
        src_text, tgt_text = item.split("-", 1)
        try:
            src_idx = int(src_text)
            tgt_idx = int(tgt_text)
        except ValueError as exc:
            raise ValueError(f"Invalid Pharaoh alignment item: {item!r}") from exc
        if src_idx < 0 or tgt_idx < 0:
            raise ValueError(f"Alignment indices must be non-negative: {item!r}")
        pairs.add((src_idx, tgt_idx))
    return pairs


def read_pharaoh_alignment_file(path: str | Path) -> list[AlignmentSet]:
    """Read one Pharaoh alignment set per line."""
    return [
        parse_pharaoh_alignment_line(line.strip())
        for line in Path(path).read_text(encoding="utf-8").splitlines()
    ]


def _as_sentence_sets(items: Iterable[Iterable[tuple[int, int]]]) -> list[AlignmentSet]:
    return [set(sentence) for sentence in items]


def alignment_metrics(
    predicted: Iterable[Iterable[tuple[int, int]]],
    sure: Iterable[Iterable[tuple[int, int]]],
    possible: Iterable[Iterable[tuple[int, int]]] | None = None,
) -> AlignmentMetrics:
    """Compute aggregate AER, precision, recall, and F1.

    Precision counts predictions that match possible links. Recall counts sure
    links recovered by the prediction. If no possible links are supplied,
    possible defaults to sure.
    """
    predicted_sets = _as_sentence_sets(predicted)
    sure_sets = _as_sentence_sets(sure)
    possible_sets = _as_sentence_sets(possible) if possible is not None else list(sure_sets)

    if len(predicted_sets) != len(sure_sets):
        raise ValueError("Predicted and sure alignment files must have the same number of lines.")
    if len(predicted_sets) != len(possible_sets):
        raise ValueError("Predicted and possible alignment files must have the same number of lines.")

    predicted_count = 0
    sure_count = 0
    possible_count = 0
    correct_sure = 0
    correct_possible = 0

    for pred_links, sure_links, possible_links in zip(predicted_sets, sure_sets, possible_sets):
        possible_links = set(possible_links) | set(sure_links)
        predicted_count += len(pred_links)
        sure_count += len(sure_links)
        possible_count += len(possible_links)
        correct_sure += len(pred_links & sure_links)
        correct_possible += len(pred_links & possible_links)

    precision = correct_possible / predicted_count if predicted_count else 0.0
    recall = correct_sure / sure_count if sure_count else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0.0
        else 0.0
    )
    aer_denominator = predicted_count + sure_count
    aer = (
        1.0 - ((correct_sure + correct_possible) / aer_denominator)
        if aer_denominator
        else 0.0
    )

    return AlignmentMetrics(
        aer=aer,
        precision=precision,
        recall=recall,
        f1=f1,
        predicted=predicted_count,
        sure=sure_count,
        possible=possible_count,
        correct_sure=correct_sure,
        correct_possible=correct_possible,
        sentences=len(predicted_sets),
    )


__all__ = [
    "AlignmentMetrics",
    "alignment_metrics",
    "parse_pharaoh_alignment_line",
    "read_pharaoh_alignment_file",
]
