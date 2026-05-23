"""Language identification and corpus cleaning modules."""

from bilingual_embeddings.langid.identifier import LanguageIdentifier
from bilingual_embeddings.langid.cleaners import (
    CorpusCleaner,
    ParallelCorpusCleaner,
    ComparableCorpusCleaner
)
from bilingual_embeddings.langid.cleaners import IndicLangDetector
from bilingual_embeddings.langid.aligners import (
    LanguageBasedAligner,
    SentenceAligner
)
from bilingual_embeddings.langid.indic_markers import (
    BinaryLangDetector,
    LANG_ALIASES,
    LANGUAGE_MARKERS,
    all_aliases,
    canonical_code,
    has_markers,
    make_binary_detector,
)

__all__ = [
    "LanguageIdentifier",
    "CorpusCleaner",
    "ParallelCorpusCleaner",
    "ComparableCorpusCleaner",
    "IndicLangDetector",
    "LanguageBasedAligner",
    "SentenceAligner",
    # Indic language markers and binary detector
    "BinaryLangDetector",
    "LANG_ALIASES",
    "LANGUAGE_MARKERS",
    "all_aliases",
    "canonical_code",
    "has_markers",
    "make_binary_detector",
]
