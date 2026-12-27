"""Local bilingual dictionary and aligned word-vector evidence."""

from functools import lru_cache
import unicodedata
import numpy as np


def tokens(text):
    return unicodedata.normalize("NFC", text).strip().split()


def dictionary(entries):
    if not isinstance(entries, dict):
        raise ValueError("Expected a bilingual dictionary")
    result = {}
    for key, values in entries.items():
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list) or not values or len(tokens(key)) != 1:
            raise ValueError("Expected one source word and its translations")
        for value in values:
            if not isinstance(value, str) or not tokens(value):
                raise ValueError("Empty or invalid translation")
            result.setdefault(tokens(key)[0], set()).add(" ".join(tokens(value)))
    return result


class WordVectors:
    """Mean-pool already aligned word vectors. NaN denotes missing evidence."""

    def __init__(self, data):
        self.tables = {}
        dim = None
        for side in ("source", "target"):
            table = {}
            for word, vector in data[side].items():
                v = np.asarray(vector, dtype=float)
                if (
                    v.ndim != 1
                    or not v.size
                    or not np.isfinite(v).all()
                    or v.size != (dim or v.size)
                ):
                    raise ValueError("Expected finite vectors with a common dimension")
                dim = v.size
                norm = np.linalg.norm(v)
                if norm > 0 and np.isfinite(norm):
                    table[unicodedata.normalize("NFC", word)] = v / norm
            if not table:
                raise ValueError("Empty vector table")
            self.tables[side] = table
        self.pool = lru_cache(maxsize=2048)(self._pool)

    def _pool(self, side, text):
        table = self.tables[side]
        words = [table[w] for w in tokens(text) if w in table]
        if words:
            v = np.mean(words, axis=0)
            norm = np.linalg.norm(v)
            if norm:
                return v / norm
        return None

    def compute_similarity_matrix(self, source, target):
        a = [self.pool("source", x) for x in source]
        b = [self.pool("target", y) for y in target]
        return np.array(
            [
                [
                    (
                        max(0.0, min(1.0, float(x @ y)))
                        if x is not None and y is not None
                        else np.nan
                    )
                    for y in b
                ]
                for x in a
            ]
        )
