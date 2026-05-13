"""Tests for NULL-alignment reduction and A3.final integration.

Pure-Python reduce_null_alignments() tests run without BhaashikPyAlign.
Tests marked requires_bhaashipyalign are skipped when the sibling package
is not importable.
"""

import pytest
import tempfile
import os
from pathlib import Path

from bilingual_embeddings.alignment.null_align import (
    reduce_null_alignments,
    BHAASHIK_ALIGN_AVAILABLE,
)

# Skip marker for BhaashikPyAlign-dependent tests
requires_bhaashik = pytest.mark.skipif(
    not BHAASHIK_ALIGN_AVAILABLE,
    reason="BhaashikPyAlign (bhaashik.align) is not available",
)


# ---------------------------------------------------------------------------
# reduce_null_alignments — pure Python, all strategies
# ---------------------------------------------------------------------------

class TestReduceNullAlignmentsAdjacent:
    """adjacent strategy: assign to immediate left or right neighbour."""

    def test_no_nulls_unchanged(self):
        pairs = [(0, 0), (0, 1), (1, 2)]
        result = reduce_null_alignments(pairs, 2, 3, strategy="adjacent")
        assert sorted(result) == sorted(pairs)

    def test_single_null_left_neighbour(self):
        # tgt[1] is NULL-aligned; tgt[0] → src[0]
        pairs = [(0, 0), (1, 2)]
        result = reduce_null_alignments(pairs, 2, 3, strategy="adjacent")
        assert (0, 1) in result   # tgt[1] inherits src[0] from left neighbour

    def test_single_null_right_neighbour(self):
        # tgt[1] is NULL-aligned; tgt[2] → src[1]
        pairs = [(0, 0), (1, 2)]
        result = reduce_null_alignments(pairs, 2, 3, strategy="adjacent")
        assert (0, 1) in result

    def test_left_priority_over_right(self):
        # tgt[1] has both left (src=0) and right (src=2) neighbours
        pairs = [(0, 0), (2, 2)]
        result = reduce_null_alignments(pairs, 3, 3, strategy="adjacent")
        # left neighbour (src=0) takes priority
        assert (0, 1) in result
        assert (2, 1) not in result

    def test_cascading_run(self):
        # tgt[1], tgt[2], tgt[3] all NULL-aligned; tgt[0] → src[0]
        pairs = [(0, 0), (1, 4)]
        result = reduce_null_alignments(pairs, 2, 5, strategy="adjacent")
        # cascades: 1←0, 2←0, 3←0 (each inherits from the left, now recovered)
        for j in [1, 2, 3]:
            assert (0, j) in result

    def test_left_edge_not_recovered_by_adjacent(self):
        # tgt[0], tgt[1], tgt[2] are NULL-aligned; anchor is only at tgt[4].
        # Cascading fills rightward from the anchor, but tgt[0..2] have no
        # aligned right-side neighbour at the time they are processed (left-to-right).
        pairs = [(0, 4), (1, 5)]
        result = reduce_null_alignments(pairs, 2, 6, strategy="adjacent")
        aligned = {ti for (_, ti) in result}
        for j in [0, 1, 2]:
            assert j not in aligned

    def test_empty_input(self):
        result = reduce_null_alignments([], 2, 3, strategy="adjacent")
        assert result == []

    def test_fully_aligned(self):
        pairs = [(0, 0), (1, 1), (1, 2)]
        result = reduce_null_alignments(pairs, 2, 3, strategy="adjacent")
        assert set(result) == set(pairs)

    def test_invalid_strategy_raises(self):
        with pytest.raises(ValueError, match="Unknown strategy"):
            reduce_null_alignments([(0, 0)], 1, 1, strategy="bogus")


class TestReduceNullAlignmentsWindow:
    """window strategy: expand search up to window positions."""

    def test_within_window(self):
        # tgt[2] NULL-aligned; tgt[0] → src[0]; window=2 reaches it
        pairs = [(0, 0), (1, 4)]
        result = reduce_null_alignments(pairs, 2, 5, strategy="window", window=2)
        assert (0, 2) in result

    def test_beyond_window_not_recovered(self):
        # tgt[0] and tgt[1] are NULL-aligned; anchor is at tgt[3] (distance 2+).
        # With window=1 only distance-1 neighbours are checked at each step.
        # Processing left-to-right: tgt[0] checks tgt[1] (unaligned) → no recovery;
        # tgt[1] checks tgt[0] (unaligned) and tgt[2] (unaligned) → no recovery.
        # tgt[2] finds tgt[3] at dist=1 and recovers; tgt[0] and tgt[1] remain unaligned.
        pairs = [(0, 3), (1, 5)]
        result = reduce_null_alignments(pairs, 2, 6, strategy="window", window=1)
        aligned = {ti for (_, ti) in result}
        assert 0 not in aligned
        assert 1 not in aligned

    def test_left_preferred_over_right(self):
        # tgt[2] has left at tgt[0] (dist=2, src=0) and right at tgt[4] (dist=2, src=1)
        # left is checked first
        pairs = [(0, 0), (1, 4)]
        result = reduce_null_alignments(pairs, 2, 5, strategy="window", window=2)
        assert (0, 2) in result

    def test_right_used_when_left_absent(self):
        # tgt[0] NULL-aligned; right at tgt[2] (dist=2, src=1)
        pairs = [(1, 2), (0, 4)]
        result = reduce_null_alignments(pairs, 2, 5, strategy="window", window=2)
        assert (1, 0) in result


class TestReduceNullAlignmentsSpan:
    """span strategy: prefer matching left+right neighbours; fall back to nearest."""

    def test_span_signal_both_match(self):
        # tgt[2] NULL; tgt[1]=src[0] and tgt[3]=src[0] → strong span signal
        pairs = [(0, 1), (0, 3)]
        result = reduce_null_alignments(pairs, 1, 5, strategy="span", window=2)
        assert (0, 2) in result

    def test_span_fallback_to_nearest(self):
        # tgt[2] NULL; tgt[1]=src[0], tgt[3]=src[1] → no span → fallback to left (nearest)
        pairs = [(0, 1), (1, 3)]
        result = reduce_null_alignments(pairs, 2, 5, strategy="span", window=2)
        assert (0, 2) in result  # left neighbour is fallback

    def test_span_right_fallback_when_no_left(self):
        # tgt[0] NULL; only right at tgt[1]=src[0]
        pairs = [(0, 1), (1, 3)]
        result = reduce_null_alignments(pairs, 2, 5, strategy="span", window=2)
        assert (0, 0) in result

    def test_cascading_verbal_complex(self):
        # Indic verbal complex scenario:
        # Bhojpuri: गइल (src[0])
        # Hindi: चले(0) गए(1) हैं(2) — all should align to गइल
        # Only चले is initially aligned to गइल; गए and हैं are NULL-aligned
        pairs = [(0, 0)]  # गइल→चले only
        result = reduce_null_alignments(pairs, 1, 3, strategy="span", window=2)
        assert (0, 1) in result   # गए recovered
        assert (0, 2) in result   # हैं recovered (cascade: गए now at src=0)


# ---------------------------------------------------------------------------
# BhaashikPyAlign bridge: pharaoh_to_a3_sentence
# ---------------------------------------------------------------------------


@requires_bhaashik
class TestPharaohToA3Sentence:
    """Test creation of WordAlignedSentenceStringPair from Pharaoh pairs."""

    def _make_sentence(self, src_words, tgt_words, pairs, sent_idx=1):
        from bilingual_embeddings.alignment.null_align import pharaoh_to_a3_sentence
        return pharaoh_to_a3_sentence(src_words, tgt_words, pairs, sent_idx=sent_idx)

    def test_basic_structure(self):
        src = ["गइल"]       # Bhojpuri
        tgt = ["चले", "गए"]  # Hindi
        pairs = [(0, 0), (0, 1)]
        sent = self._make_sentence(src, tgt, pairs)
        text = str(sent)
        assert "# Sentence pair (1)" in text
        assert "source length 1" in text
        assert "target length 2" in text

    def test_aligned_words_appear_in_output(self):
        src = ["गइल", "बा"]
        tgt = ["चले", "गए", "हैं"]
        pairs = [(0, 0), (0, 1), (1, 2)]
        sent = self._make_sentence(src, tgt, pairs)
        text = str(sent)
        # Source words on line 2 (BhaashikPyAlign "src" = Hindi target)
        lines = text.strip().split("\n")
        assert "चले" in lines[1] and "गए" in lines[1] and "हैं" in lines[1]
        # Bhojpuri on line 3
        assert "गइल" in lines[2]
        assert "बा" in lines[2]

    def test_null_aligned_target_word(self):
        src = ["गइल"]
        tgt = ["चले", "गए", "हैं"]
        pairs = [(0, 0), (0, 1)]  # हैं (tgt[2]) is NULL-aligned
        sent = self._make_sentence(src, tgt, pairs)
        text = str(sent)
        # NULL entry should contain "3" (Hindi position 3, 1-based) for हैं
        lines = text.strip().split("\n")
        assert "NULL" in lines[2]
        assert "3" in lines[2].split("NULL")[1].split("}")[0]

    def test_fully_aligned_no_null(self):
        src = ["गइल"]
        tgt = ["चले", "गए"]
        pairs = [(0, 0), (0, 1)]
        sent = self._make_sentence(src, tgt, pairs)
        text = str(sent)
        lines = text.strip().split("\n")
        # NULL entry should be empty
        null_part = lines[2].split("NULL")[1].split("}")[0]
        assert null_part.strip() in ("({", "({ ", "{", "")

    def test_empty_src_produces_valid_structure(self):
        src = []
        tgt = ["चले"]
        pairs = []
        sent = self._make_sentence(src, tgt, pairs)
        assert "# Sentence pair" in str(sent)


# ---------------------------------------------------------------------------
# BhaashikPyAlign bridge: round-trip Pharaoh → A3.final → pairs
# ---------------------------------------------------------------------------


@requires_bhaashik
class TestA3PairRoundTrip:
    """Verify _a3_pair_to_pharaoh_pairs round-trips correctly."""

    def test_round_trip_basic(self):
        from bilingual_embeddings.alignment.null_align import (
            pharaoh_to_a3_sentence,
            _a3_pair_to_pharaoh_pairs,
        )
        src = ["गइल", "बा"]
        tgt = ["चले", "गए", "हैं"]
        original_pairs = [(0, 0), (0, 1), (1, 2)]
        sent = pharaoh_to_a3_sentence(src, tgt, original_pairs)
        recovered, src_len, tgt_len = _a3_pair_to_pharaoh_pairs(sent)
        assert src_len == 2
        assert tgt_len == 3
        assert sorted(recovered) == sorted(original_pairs)

    def test_round_trip_with_null_aligned(self):
        from bilingual_embeddings.alignment.null_align import (
            pharaoh_to_a3_sentence,
            _a3_pair_to_pharaoh_pairs,
        )
        src = ["गइल"]
        tgt = ["चले", "गए", "हैं"]
        # हैं is NULL-aligned (not in pairs)
        original_pairs = [(0, 0), (0, 1)]
        sent = pharaoh_to_a3_sentence(src, tgt, original_pairs)
        recovered, src_len, tgt_len = _a3_pair_to_pharaoh_pairs(sent)
        # NULL alignments are NOT in the recovered pairs (only non-NULL)
        assert sorted(recovered) == sorted(original_pairs)
        assert tgt_len == 3


# ---------------------------------------------------------------------------
# BhaashikPyAlign bridge: reduce_null_alignments_file
# ---------------------------------------------------------------------------


@requires_bhaashik
class TestReduceNullAlignmentsFile:
    """Test file-level NULL reduction using BhaashikPyAlign I/O."""

    def _make_a3_file(self, entries, path: str) -> None:
        """Write a minimal A3.final file with the given (src_words, tgt_words, pairs) entries."""
        from bilingual_embeddings.alignment.null_align import (
            pharaoh_to_a3_sentence,
            GIZAPPA3FinalFile,
        )
        out = GIZAPPA3FinalFile(path)
        for idx, (src, tgt, pairs) in enumerate(entries, start=1):
            out.add_sentence_pair_at_end(pharaoh_to_a3_sentence(src, tgt, pairs, sent_idx=idx))
        out.save_file_as(path, "UTF-8")

    def test_reduces_null_alignments(self):
        from bilingual_embeddings.alignment.null_align import (
            reduce_null_alignments_file,
            GIZAPPA3FinalFile,
            _a3_pair_to_pharaoh_pairs,
        )
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "in.A3.final")
            out_path = os.path.join(tmp, "out.A3.final")

            # गइल→चले,गए; हैं is NULL-aligned
            self._make_a3_file(
                [
                    (["गइल"], ["चले", "गए", "हैं"], [(0, 0), (0, 1)]),
                ],
                in_path,
            )
            n = reduce_null_alignments_file(in_path, out_path, strategy="adjacent")
            assert n == 1

            out = GIZAPPA3FinalFile(out_path)
            out.read_file()
            sent = out.get_sentence_pair(1)
            recovered, src_len, tgt_len = _a3_pair_to_pharaoh_pairs(sent)
            # After adjacent reduction, हैं (tgt[2]) should be aligned to गइल (src[0])
            assert (0, 2) in recovered

    def test_multiple_pairs_processed(self):
        from bilingual_embeddings.alignment.null_align import reduce_null_alignments_file
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "in.A3.final")
            out_path = os.path.join(tmp, "out.A3.final")
            self._make_a3_file(
                [
                    (["a"], ["x", "y"], [(0, 0)]),
                    (["b", "c"], ["p", "q", "r"], [(0, 0), (1, 2)]),
                ],
                in_path,
            )
            n = reduce_null_alignments_file(in_path, out_path, strategy="adjacent")
            assert n == 2

    def test_output_file_created(self):
        from bilingual_embeddings.alignment.null_align import reduce_null_alignments_file
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "in.A3.final")
            out_path = os.path.join(tmp, "out.A3.final")
            self._make_a3_file(
                [(["src"], ["tgt"], [(0, 0)])],
                in_path,
            )
            reduce_null_alignments_file(in_path, out_path)
            assert Path(out_path).exists()
            assert Path(out_path).stat().st_size > 0


# ---------------------------------------------------------------------------
# CLI: --help exits zero and mentions new flags
# ---------------------------------------------------------------------------


class TestWordAlignCLI:
    """Test that the CLI parser accepts the new flags."""

    def test_help_exits_zero(self):
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "-m", "bilingual_embeddings.word_align_cli", "--help"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "a3" in result.stdout
        assert "reduce-nulls" in result.stdout
        assert "null-reduce-strategy" in result.stdout
        assert "a3-input" in result.stdout

    def test_pharaoh_format_default(self, tmp_path):
        src_file = tmp_path / "src.txt"
        tgt_file = tmp_path / "tgt.txt"
        src_file.write_text("hello world\n", encoding="utf-8")
        tgt_file.write_text("bonjour monde\n", encoding="utf-8")
        # Parser should accept pharaoh as default without error
        import argparse
        from bilingual_embeddings.word_align_cli import _build_parser
        parser = _build_parser()
        args = parser.parse_args(["--src", str(src_file), "--tgt", str(tgt_file)])
        assert args.format == "pharaoh"
        assert args.reduce_nulls is False
        assert args.null_reduce_strategy == "adjacent"
        assert args.null_reduce_window == 2

    def test_a3_format_accepted(self, tmp_path):
        from bilingual_embeddings.word_align_cli import _build_parser
        src = tmp_path / "src.txt"
        tgt = tmp_path / "tgt.txt"
        src.write_text("x\n")
        tgt.write_text("y\n")
        args = _build_parser().parse_args([
            "--src", str(src), "--tgt", str(tgt), "--format", "a3",
            "--reduce-nulls", "--null-reduce-strategy", "span",
            "--null-reduce-window", "3",
        ])
        assert args.format == "a3"
        assert args.reduce_nulls is True
        assert args.null_reduce_strategy == "span"
        assert args.null_reduce_window == 3

    def test_a3_input_accepted(self, tmp_path):
        from bilingual_embeddings.word_align_cli import _build_parser
        a3 = tmp_path / "in.A3.final"
        a3.write_text("dummy\n")
        out = tmp_path / "out.A3.final"
        args = _build_parser().parse_args([
            "--a3-input", str(a3), "--output", str(out), "--reduce-nulls",
        ])
        assert args.a3_input == str(a3)
        assert args.reduce_nulls is True
