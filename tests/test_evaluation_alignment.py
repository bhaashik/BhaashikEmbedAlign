"""Tests for alignment evaluation metrics."""

import pytest

from bilingual_embeddings.evaluation.alignment import (
    alignment_metrics,
    parse_pharaoh_alignment_line,
    read_pharaoh_alignment_file,
)


def test_parse_pharaoh_alignment_line_deduplicates_pairs():
    assert parse_pharaoh_alignment_line("0-0 1-2 1-2") == {(0, 0), (1, 2)}


def test_parse_pharaoh_alignment_line_rejects_bad_items():
    with pytest.raises(ValueError, match="Invalid Pharaoh"):
        parse_pharaoh_alignment_line("0:0")


def test_alignment_metrics_perfect_prediction():
    metrics = alignment_metrics(
        predicted=[[(0, 0), (1, 1)]],
        sure=[[(0, 0), (1, 1)]],
    )

    assert metrics.aer == pytest.approx(0.0)
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.f1 == pytest.approx(1.0)


def test_alignment_metrics_uses_possible_for_precision_and_aer():
    metrics = alignment_metrics(
        predicted=[[(0, 0), (1, 1)]],
        sure=[[(0, 0)]],
        possible=[[(0, 0), (1, 1)]],
    )

    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.aer == pytest.approx(0.0)
    assert metrics.correct_sure == 1
    assert metrics.correct_possible == 2


def test_alignment_metrics_partial_prediction():
    metrics = alignment_metrics(
        predicted=[[(0, 0), (2, 2)]],
        sure=[[(0, 0), (1, 1)]],
    )

    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.f1 == pytest.approx(0.5)
    assert metrics.aer == pytest.approx(0.5)


def test_alignment_metrics_rejects_line_count_mismatch():
    with pytest.raises(ValueError, match="same number"):
        alignment_metrics(predicted=[[(0, 0)]], sure=[[(0, 0)], [(1, 1)]])


def test_read_pharaoh_alignment_file_preserves_empty_lines(tmp_path):
    path = tmp_path / "align.txt"
    path.write_text("0-0\n\n1-2 2-1\n", encoding="utf-8")

    assert read_pharaoh_alignment_file(path) == [
        {(0, 0)},
        set(),
        {(1, 2), (2, 1)},
    ]
