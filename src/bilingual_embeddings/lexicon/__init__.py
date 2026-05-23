"""Seed lexicon construction utilities for low-resource alignment."""

from bilingual_embeddings.lexicon.extract import ExtractionConfig, extract_from_parallel
from bilingual_embeddings.lexicon.io import LexiconEntry, read_lexicon, write_lexicon
from bilingual_embeddings.lexicon.merge import filter_lexicon, merge_lexicons
from bilingual_embeddings.lexicon.score import normalized_edit_similarity, score_lexicon_entries
from bilingual_embeddings.lexicon.stats import lexicon_stats

__all__ = [
    "ExtractionConfig",
    "LexiconEntry",
    "extract_from_parallel",
    "filter_lexicon",
    "lexicon_stats",
    "merge_lexicons",
    "normalized_edit_similarity",
    "read_lexicon",
    "score_lexicon_entries",
    "write_lexicon",
]
