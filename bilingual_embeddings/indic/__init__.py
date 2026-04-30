"""Indic language profiles for low-resource alignment workflows.

The public helpers in this package canonicalize language identifiers to
ISO 639-3 codes. Short codes such as ``hi`` are accepted only as aliases.
"""

from bilingual_embeddings.indic.languages import (
    BRIDGE_LANGUAGE,
    LOW_RESOURCE_INDIC_LANGUAGES,
    SUPPORTED_INDIC_LANGUAGES,
    LanguageProfile,
    all_aliases,
    canonical_code,
    get_profile,
    is_low_resource_indic,
    iter_profiles,
)
from bilingual_embeddings.indic.normalization import (
    IndicNormalizationConfig,
    NormalizationStats,
    iter_normalized_lines,
    language_summary,
    normalize_file,
    normalize_lines,
    normalize_parallel_pair,
    normalize_text,
)

__all__ = [
    "BRIDGE_LANGUAGE",
    "LOW_RESOURCE_INDIC_LANGUAGES",
    "SUPPORTED_INDIC_LANGUAGES",
    "LanguageProfile",
    "all_aliases",
    "canonical_code",
    "get_profile",
    "IndicNormalizationConfig",
    "is_low_resource_indic",
    "iter_profiles",
    "iter_normalized_lines",
    "language_summary",
    "NormalizationStats",
    "normalize_file",
    "normalize_lines",
    "normalize_parallel_pair",
    "normalize_text",
]
