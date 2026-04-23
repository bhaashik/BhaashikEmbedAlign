"""
Parallel corpus repair and normalization module.

This package provides tools to repair and normalize mixed-up, noisy parallel corpora:
- Detect and fix pair orientation (source-target vs target-source)
- Detect and normalize delimiters (tab, blank lines, etc.)
- Match sentences using similarity measures
- Fix missing, misaligned, split, or joined sentences
- Standardize output to SMT-style parallel files

Minimal coupling with langid module - uses dependency injection for language detection.
"""

from bilingual_embeddings.corpus_repair.detector import (
    OrientationDetector,
    DelimiterDetector,
    NoiseDetector
)
from bilingual_embeddings.corpus_repair.matcher import (
    SentenceMatcher,
    SimilarityScorer
)
from bilingual_embeddings.corpus_repair.corrector import (
    PairCorrector,
    SentenceSplitter,
    SentenceJoiner
)
from bilingual_embeddings.corpus_repair.pipeline import (
    CorpusRepairPipeline,
    RepairConfig
)
from bilingual_embeddings.corpus_repair.sentence_aligner import (
    DPSentenceAligner,
    AlignmentResult,
    split_multi_sentence_lines,
)
from bilingual_embeddings.corpus_repair.bilingual_scorer import (
    BilingualSentenceScorer,
)

__all__ = [
    "OrientationDetector",
    "DelimiterDetector",
    "NoiseDetector",
    "SentenceMatcher",
    "SimilarityScorer",
    "PairCorrector",
    "SentenceSplitter",
    "SentenceJoiner",
    "CorpusRepairPipeline",
    "RepairConfig",
    "DPSentenceAligner",
    "AlignmentResult",
    "split_multi_sentence_lines",
    "BilingualSentenceScorer",
]
