"""Distinctive grammatical marker sets for closely related Indic languages.

All supported languages use Devanagari script, which means general LID tools
(langid, GlotLID, FastText) cannot reliably distinguish them from Hindi.
This module provides marker-based binary discrimination restricted to exactly
two classes — making it precise for the language pair in question.

Supported with marker data: bho, hin, mai, mag
Language aliases (for filename suffix discovery): all major Indic languages

Usage::

    from bilingual_embeddings.langid.indic_markers import (
        make_binary_detector, canonical_code, all_aliases, LANGUAGE_MARKERS
    )

    detector = make_binary_detector("bho", "hin")
    lang, conf = detector("हम एगो आन्हर भिखारी हई")
    # → ('bho', 0.8)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Grammatical marker dictionaries
# keyed by canonical 3-letter ISO 639-3 code
# ---------------------------------------------------------------------------

LANGUAGE_MARKERS: Dict[str, List[str]] = {

    # Bhojpuri — distinctive verb endings, particles, postpositions
    "bho": [
        "बा", "बाड़े", "बाड़ी", "बानी", "रहल", "भइल",
        "गइल", "करत", "जात", "आवत", "जाला", "आइल",
        "हमनी", "रउआ", "खातिर", "लेखा", "हमहूँ", "हईं",
        "बाकि", "काहें", "केहू", "बा।", "हव", "ह",
        "बाटे", "रहलीं", "जइबे", "कहलस", "कहले",
    ],

    # Hindi — standard modern Hindi markers
    "hin": [
        "है", "हैं", "था", "थे", "थी", "थीं",
        "हुआ", "हुई", "हुए", "गया", "गई", "गए",
        "रहा", "रही", "रहे", "किया", "किए",
        "होता", "होती", "होते", "जाता", "जाती", "जाते",
        "करता", "करती", "करते", "देता", "देती", "देते",
        "सकता", "सकती", "सकते", "चाहिए", "पड़ता",
        "नहीं", "अगर", "लेकिन", "क्योंकि",
        "यह", "वह", "इस", "उस", "जो", "जिस",
    ],

    # Maithili — distinctive verb forms and postpositions
    "mai": [
        "अछि", "छैक", "छथि", "छथिन", "छलाह", "छल", "गेल", "जायत",
        "होयत", "रहल", "भेल", "देलक", "लेलक", "कएलक", "केलक",
        "बाला", "सभ", "सँ", "कऽ", "मे", "केँ", "लेल",
        "नहि", "आ", "ओ", "ई", "जे", "तऽ", "जखन",
        "छथिन्ह", "छलीह", "छलहुँ", "अछिन्ह", "छियैक",
        "बजलाह", "कहलखिन्ह", "देलखिन्ह", "गेलाह",
    ],

    # Magahi — distinctive verbal endings and forms
    "mag": [
        "हई", "हय", "हउ", "हथ", "हलई", "गेलई", "रहलई",
        "करलक", "बोललक", "देखलक", "अइलक", "गइलक",
        "बाटे", "खातिर", "लगी", "ले",
        "हमरा", "तोहरा", "ओकरा", "ई", "उ",
        "रहलउ", "कहलकई", "देखलकई",
    ],
}

# ---------------------------------------------------------------------------
# Language aliases: canonical 3-letter ISO 639-3 → file suffixes / names
# Used for auto-discovering markup files in a directory
# ---------------------------------------------------------------------------

LANG_ALIASES: Dict[str, List[str]] = {
    "bho": ["bho", "bh", "bhojpuri"],
    "hin": ["hin", "hi", "hindi"],
    "mai": ["mai", "mt", "maithili"],
    "mag": ["mag", "mg", "magahi"],
    "en":  ["en",  "eng", "english"],
    "bn":  ["bn",  "ben", "bangla", "bengali"],
    "ur":  ["ur",  "urd", "urdu"],
    "ne":  ["ne",  "nep", "nepali"],
    "pa":  ["pa",  "pan", "punjabi"],
    "mr":  ["mr",  "mar", "marathi"],
    "gu":  ["gu",  "guj", "gujarati"],
    "ta":  ["ta",  "tam", "tamil"],
    "te":  ["te",  "tel", "telugu"],
    "kn":  ["kn",  "kan", "kannada"],
    "ml":  ["ml",  "mal", "malayalam"],
    "or":  ["or",  "ori", "odia"],
    "sa":  ["sa",  "san", "sanskrit"],
}

# Reverse lookup: alias → canonical
_ALIAS_TO_CANONICAL: Dict[str, str] = {
    alias: code
    for code, aliases in LANG_ALIASES.items()
    for alias in aliases
}

# Languages for which marker-based LID is available
SUPPORTED_MARKER_LANGS = set(LANGUAGE_MARKERS)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def canonical_code(lang: str) -> str:
    """Resolve any code variant or name to the canonical 3-letter ISO code.

    Examples::

        canonical_code("hi")        → "hin"
        canonical_code("bhojpuri")  → "bho"
        canonical_code("hin")       → "hin"

    Raises:
        ValueError: If the code is not in the alias table.
    """
    result = _ALIAS_TO_CANONICAL.get(lang.lower())
    if result is None:
        raise ValueError(
            f"Unknown language code or name: {lang!r}. "
            f"Supported: {', '.join(sorted(LANG_ALIASES))}"
        )
    return result


def all_aliases(lang: str) -> List[str]:
    """Return all known file-suffix aliases for a language."""
    return LANG_ALIASES[canonical_code(lang)]


def has_markers(lang: str) -> bool:
    """Return True if marker-based LID data is available for *lang*."""
    try:
        return canonical_code(lang) in SUPPORTED_MARKER_LANGS
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Binary language detector
# ---------------------------------------------------------------------------

class BinaryLangDetector:
    """Language detector restricted to exactly two language classes.

    Uses distinctive grammatical markers (token or sub-string presence) to
    discriminate between two languages that share a script.  Because only
    the two specified languages are considered, discrimination is sharper
    than a general-purpose LID tool.

    Args:
        lang1: Source language (3-letter ISO code or any alias)
        lang2: Target language (3-letter ISO code or any alias)

    Raises:
        KeyError: If marker data is not available for either language.

    Example::

        detector = BinaryLangDetector("bho", "hin")
        lang, conf = detector("हम एगो आन्हर भिखारी हई")
        # → ('bho', 0.85)
    """

    def __init__(self, lang1: str, lang2: str) -> None:
        self.lang1 = canonical_code(lang1)
        self.lang2 = canonical_code(lang2)

        for code in (self.lang1, self.lang2):
            if code not in LANGUAGE_MARKERS:
                raise KeyError(
                    f"No marker data for {code!r}. "
                    f"Available: {', '.join(sorted(LANGUAGE_MARKERS))}"
                )

        self._set1 = set(LANGUAGE_MARKERS[self.lang1])
        self._set2 = set(LANGUAGE_MARKERS[self.lang2])

    def __call__(self, text: str) -> Tuple[str, float]:
        return self.identify(text)

    def identify(self, text: str) -> Tuple[str, float]:
        """Return ``(language_code, confidence)`` for *text*.

        Confidence = winner marker count / total marker count.
        Returns ``('unknown', 0.0)`` when no markers match.
        """
        if not text or not text.strip():
            return ("unknown", 0.0)

        c1 = sum(1 for m in self._set1 if m in text)
        c2 = sum(1 for m in self._set2 if m in text)
        total = c1 + c2

        if total == 0:
            return ("unknown", 0.0)

        if c1 >= c2:
            return (self.lang1, c1 / total)
        return (self.lang2, c2 / total)


def make_binary_detector(lang1: str, lang2: str) -> BinaryLangDetector:
    """Create a :class:`BinaryLangDetector` for the given language pair.

    Args:
        lang1: Source language code (3-letter ISO or alias)
        lang2: Target language code (3-letter ISO or alias)

    Returns:
        :class:`BinaryLangDetector` for lang1 vs lang2.

    Raises:
        KeyError: If marker data is not available for either language.
    """
    return BinaryLangDetector(lang1, lang2)
