"""Dynamic-programming sentence aligner for parallel corpus repair.

Replaces the line-by-line greedy matching with a global DP alignment
(inspired by Vecalign / Gale-Church) that handles 1:1, 1:N, N:1, and
0:1/1:0 alignments, plus contiguous block-reversal detection.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import logging
import numpy as np


logger = logging.getLogger(__name__)

# Alignment type labels
ALIGN_11 = '1:1'
ALIGN_12 = '1:2'
ALIGN_21 = '2:1'
ALIGN_10 = '1:0'
ALIGN_01 = '0:1'


@dataclass
class AlignmentResult:
    """Result of DP sentence alignment."""

    pairs: List[Tuple[str, str]]
    unmatched_source: List[str] = field(default_factory=list)
    unmatched_target: List[str] = field(default_factory=list)
    confidence_scores: List[float] = field(default_factory=list)
    alignment_types: List[str] = field(default_factory=list)
    reversed_blocks: int = 0

    @property
    def n_aligned(self) -> int:
        return len(self.pairs)

    def high_confidence_pairs(self, threshold: float = 0.5) -> List[Tuple[str, str]]:
        """Return only pairs above a confidence threshold."""
        return [
            p for p, s in zip(self.pairs, self.confidence_scores)
            if s >= threshold
        ]


class DPSentenceAligner:
    """Align source and target sentences using dynamic programming.

    Supports 1:1, 1:2, 2:1, 1:0, and 0:1 alignments.  Optionally
    detects and fixes contiguous block reversals before alignment.

    Args:
        scorer: An object with a ``compute_similarity_matrix(src, tgt)``
            method (e.g. ``BilingualSentenceScorer`` or ``SimilarityScorer``).
        gap_penalty: Cost of skipping a sentence on either side (1:0 / 0:1).
        merge_penalty: Extra cost for merging two sentences into one (2:1).
        split_penalty: Extra cost for splitting one sentence into two (1:2).
        reversal_threshold: Minimum improvement ratio for accepting a
            block reversal.
    """

    def __init__(
        self,
        scorer,
        gap_penalty: float = 0.3,
        merge_penalty: float = 0.1,
        split_penalty: float = 0.1,
        reversal_threshold: float = 0.15,
    ):
        self.scorer = scorer
        self.gap_penalty = gap_penalty
        self.merge_penalty = merge_penalty
        self.split_penalty = split_penalty
        self.reversal_threshold = reversal_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def align(
        self,
        src_sents: List[str],
        tgt_sents: List[str],
        detect_reversals: bool = True,
    ) -> AlignmentResult:
        """Globally align *src_sents* to *tgt_sents*.

        Returns an :class:`AlignmentResult` with aligned pairs,
        unmatched sentences, per-pair scores, and types.
        """
        if not src_sents or not tgt_sents:
            return AlignmentResult(
                pairs=[],
                unmatched_source=list(src_sents),
                unmatched_target=list(tgt_sents),
            )

        # Step 1: detect and fix block reversals
        reversed_blocks = 0
        if detect_reversals:
            sim_matrix = self.scorer.compute_similarity_matrix(
                src_sents, tgt_sents
            )
            blocks = self._detect_block_reversals(
                src_sents, tgt_sents, sim_matrix
            )
            if blocks:
                reversed_blocks = len(blocks)
                src_sents, tgt_sents = self._fix_block_reversals(
                    src_sents, tgt_sents, blocks
                )
                logger.info("Fixed %d reversed block(s).", reversed_blocks)

        # Step 2: compute similarity matrix (possibly updated after reversal fix)
        sim_matrix = self.scorer.compute_similarity_matrix(
            src_sents, tgt_sents
        )

        # Step 3: run DP alignment
        alignment = self._dp_align(src_sents, tgt_sents, sim_matrix)

        # Step 4: build result
        pairs = []
        scores = []
        types = []
        used_src = set()
        used_tgt = set()

        for src_idxs, tgt_idxs, score, atype in alignment:
            src_text = ' '.join(src_sents[i] for i in src_idxs)
            tgt_text = ' '.join(tgt_sents[j] for j in tgt_idxs)
            pairs.append((src_text, tgt_text))
            scores.append(score)
            types.append(atype)
            used_src.update(src_idxs)
            used_tgt.update(tgt_idxs)

        unmatched_src = [
            src_sents[i] for i in range(len(src_sents)) if i not in used_src
        ]
        unmatched_tgt = [
            tgt_sents[j] for j in range(len(tgt_sents)) if j not in used_tgt
        ]

        return AlignmentResult(
            pairs=pairs,
            unmatched_source=unmatched_src,
            unmatched_target=unmatched_tgt,
            confidence_scores=scores,
            alignment_types=types,
            reversed_blocks=reversed_blocks,
        )

    # ------------------------------------------------------------------
    # DP alignment core
    # ------------------------------------------------------------------

    def align_path(self, source, target, detect_reversals=False):
        """Return the full path including gaps, indexed into original inputs."""
        order = list(range(len(target)))
        if not source or not target:
            matrix = np.empty((len(source), len(target)))
        else:
            matrix = np.asarray(self.scorer.compute_similarity_matrix(source, target))
            if matrix.shape != (len(source), len(target)) or not np.isfinite(matrix).all():
                raise ValueError("Invalid sentence similarity matrix")
            if detect_reversals:
                blocks = self._detect_block_reversals(source, target, matrix)
                _, order = self._fix_block_reversals(source, order, blocks)
                matrix = matrix[:, order]
        path = self._dp_align(source, target, matrix, keep_gaps=True)
        return [(si, tuple(order[j] for j in ti), float(score), kind)
                for si, ti, score, kind in path]

    def _dp_align(
        self,
        src_sents: List[str],
        tgt_sents: List[str],
        sim_matrix: np.ndarray,
        keep_gaps: bool = False,
    ) -> List[Tuple[Tuple[int, ...], Tuple[int, ...], float, str]]:
        """Run dynamic programming to find the optimal alignment path.

        Returns a list of ``(src_indices, tgt_indices, score, type)``
        tuples.
        """
        m = len(src_sents)
        n = len(tgt_sents)

        # cost[i][j] = best cumulative score aligning src[:i] with tgt[:j]
        INF = float('-inf')
        cost = np.full((m + 1, n + 1), INF)
        back = [[None] * (n + 1) for _ in range(m + 1)]

        cost[0][0] = 0.0

        for i in range(m + 1):
            for j in range(n + 1):
                if cost[i][j] == INF:
                    continue
                cur = cost[i][j]

                # 1:1 alignment
                if i < m and j < n:
                    s = sim_matrix[i, j]
                    val = cur + s
                    if val > cost[i + 1][j + 1]:
                        cost[i + 1][j + 1] = val
                        back[i + 1][j + 1] = (i, j, ALIGN_11)

                # 1:0 — skip source sentence
                if i < m:
                    val = cur - self.gap_penalty
                    if val > cost[i + 1][j]:
                        cost[i + 1][j] = val
                        back[i + 1][j] = (i, j, ALIGN_10)

                # 0:1 — skip target sentence
                if j < n:
                    val = cur - self.gap_penalty
                    if val > cost[i][j + 1]:
                        cost[i][j + 1] = val
                        back[i][j + 1] = (i, j, ALIGN_01)

                # 1:2 — one source maps to two target sentences
                if i < m and j + 1 < n:
                    s = (sim_matrix[i, j] + sim_matrix[i, j + 1]) / 2
                    val = cur + s - self.split_penalty
                    if val > cost[i + 1][j + 2]:
                        cost[i + 1][j + 2] = val
                        back[i + 1][j + 2] = (i, j, ALIGN_12)

                # 2:1 — two source sentences map to one target
                if i + 1 < m and j < n:
                    s = (sim_matrix[i, j] + sim_matrix[i + 1, j]) / 2
                    val = cur + s - self.merge_penalty
                    if val > cost[i + 2][j + 1]:
                        cost[i + 2][j + 1] = val
                        back[i + 2][j + 1] = (i, j, ALIGN_21)

        # Backtrace
        alignment = []
        i, j = m, n
        while i > 0 or j > 0:
            if back[i][j] is None:
                # Shouldn't happen if gap penalties are finite, but
                # handle gracefully
                break
            pi, pj, atype = back[i][j]

            if atype == ALIGN_11:
                alignment.append(((pi,), (pj,), sim_matrix[pi, pj], atype))
            elif atype == ALIGN_10:
                alignment.append(((pi,), (), -self.gap_penalty, atype))
            elif atype == ALIGN_01:
                alignment.append(((), (pj,), -self.gap_penalty, atype))
            elif atype == ALIGN_12:
                s = (sim_matrix[pi, pj] + sim_matrix[pi, pj + 1]) / 2
                alignment.append(((pi,), (pj, pj + 1), s, atype))
            elif atype == ALIGN_21:
                s = (sim_matrix[pi, pj] + sim_matrix[pi + 1, pj]) / 2
                alignment.append(((pi, pi + 1), (pj,), s, atype))

            i, j = pi, pj

        alignment.reverse()
        if keep_gaps:
            return alignment

        # Filter out pure gap entries (keep only pairs with both sides)
        filtered = [
            (si, ti, sc, at) for si, ti, sc, at in alignment
            if si and ti
        ]
        return filtered

    # ------------------------------------------------------------------
    # Block reversal detection
    # ------------------------------------------------------------------

    def _detect_block_reversals(
        self,
        src_sents: List[str],
        tgt_sents: List[str],
        sim_matrix: np.ndarray,
        min_block_size: int = 3,
    ) -> List[Tuple[int, int, int, int]]:
        """Detect contiguous blocks where src-tgt order is reversed.

        Scans for square sub-blocks where the anti-diagonal similarity
        is significantly higher than the main diagonal, indicating a
        reversed section.

        Returns:
            List of ``(src_start, src_end, tgt_start, tgt_end)`` blocks.
        """
        m, n = sim_matrix.shape
        blocks = []
        min_size = min(min_block_size, min(m, n))

        # Slide a window along the diagonal
        max_diag = min(m, n)
        i = 0
        while i < max_diag:
            # Try expanding a block from (i, i)
            best_size = 0
            best_improvement = 0.0

            for size in range(min_size, min(max_diag - i, 20) + 1):
                # Extract sub-block
                sub = sim_matrix[i:i + size, i:i + size]

                # Main diagonal average (normal alignment)
                diag_avg = np.mean(np.diag(sub))

                # Anti-diagonal average (reversed alignment)
                anti_diag = np.array([sub[k, size - 1 - k] for k in range(size)])
                anti_avg = np.mean(anti_diag)

                improvement = anti_avg - diag_avg
                if improvement > self.reversal_threshold:
                    best_size = size
                    best_improvement = improvement

            if best_size >= min_size:
                blocks.append((i, i + best_size, i, i + best_size))
                logger.info(
                    "Detected reversed block: src[%d:%d] <-> tgt[%d:%d] "
                    "(improvement=%.3f)",
                    i, i + best_size, i, i + best_size, best_improvement,
                )
                i += best_size
            else:
                i += 1

        return blocks

    def _fix_block_reversals(
        self,
        src_sents: List[str],
        tgt_sents: List[str],
        blocks: List[Tuple[int, int, int, int]],
    ) -> Tuple[List[str], List[str]]:
        """Reverse the target sentences within detected reversed blocks."""
        tgt_fixed = list(tgt_sents)

        for src_start, src_end, tgt_start, tgt_end in blocks:
            tgt_fixed[tgt_start:tgt_end] = list(
                reversed(tgt_sents[tgt_start:tgt_end])
            )

        return list(src_sents), tgt_fixed


def split_multi_sentence_lines(
    lines: List[str],
    delimiters: str = '।|\\.',
) -> List[str]:
    """Split lines that contain multiple sentences.

    Uses sentence-ending punctuation (period, Devanagari danda, etc.)
    as delimiters.  Returns a flat list of individual sentences.
    """
    import re

    pattern = re.compile(f'(?<=[{delimiters}])\\s+')
    result = []

    for line in lines:
        parts = pattern.split(line.strip())
        for part in parts:
            part = part.strip()
            if part:
                result.append(part)

    return result
