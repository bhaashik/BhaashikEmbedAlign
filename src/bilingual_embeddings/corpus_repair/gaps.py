"""Opt-in banded sentence alignment with explicit gaps and scored joins."""

from collections import Counter
from functools import lru_cache
from math import isfinite
import re
import unicodedata


def _features(text):
    text = unicodedata.normalize("NFC", text).strip()
    compact = "".join(text.split())
    return (
        len(compact),
        Counter(compact[i : i + 2] for i in range(len(compact) - 1)),
        tuple(sorted(re.findall(r"\d+", text))),
    )


def gap_path(source, target, scorer, width=24, max_cells=1000000):
    """Return original indices. Band follows the diagonal at the observed length ratio."""
    m, n = len(source), len(target)
    if width < 1:
        raise ValueError("Band width must be positive")
    if not m or not n:
        return [((i,), (), None, "1:0") for i in range(m)] + [
            ((), (j,), None, "0:1") for j in range(n)
        ]

    def bounds(i):
        mid = round(i * n / m)
        return range(max(0, mid - width), min(n, mid + width) + 1)

    if sum(len(bounds(i)) for i in range(m + 1)) > max_cells:
        raise ValueError("Band too large. Split into smaller documents or narrow the band.")

    @lru_cache(maxsize=512)
    def part(side, end, size):
        text = " ".join((source if side == 0 else target)[end - size : end])
        return text, _features(text)

    # Cost and back pointers are separate. Only three score rows are needed.
    trace = {}
    costs = {}
    for i in range(m + 1):
        costs[i] = {}
        costs.pop(i - 3, None)
        for j in bounds(i):
            if not i and not j:
                costs[i][j] = 0
                continue
            best = float("-inf")
            for a, b in ((1, 1), (1, 0), (0, 1), (1, 2), (2, 1)):
                if i < a or j < b or j - b not in costs[i - a]:
                    continue
                score = None
                gain = -0.26
                if a and b:
                    x, (u, left, nums) = part(0, i, a)
                    y, (v, right, digits) = part(1, j, b)
                    overlap = 2 * sum((left & right).values()) / max(1, u + v - 2)
                    length = min(u, v) / max(1, u, v)
                    if hasattr(scorer, "score") and getattr(scorer, "embeddings", None) is None:
                        lexical = scorer.score(x, y)
                    else:
                        lexical = float(scorer.compute_similarity_matrix([x], [y])[0, 0])
                    if not isfinite(lexical):
                        raise ValueError("Nonfinite similarity")
                    score = 0.35 * length + 0.35 * lexical + 0.30 * overlap
                    if nums or digits:
                        score += 0.08 if nums == digits else -0.22
                    score = max(0.0, min(1.0, score))
                    gain = score - 0.4
                    if a + b == 3:
                        # Prefer an explicit omission over absorbing an unrelated neighbour.
                        gain -= 0.39
                total = costs[i - a][j - b] + gain
                if total > best:
                    best = total
                    trace[i, j] = (a, b, score)
            if best > float("-inf"):
                costs[i][j] = best
    path = []
    i, j = m, n
    while i or j:
        if (i, j) not in trace:
            raise ValueError("No path in this band. Increase --band.")
        a, b, score = trace[i, j]
        path.append((tuple(range(i - a, i)), tuple(range(j - b, j)), score, f"{a}:{b}"))
        i -= a
        j -= b
    return path[::-1]
