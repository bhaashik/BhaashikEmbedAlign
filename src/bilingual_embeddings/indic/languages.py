"""ISO 639-3 language profiles for Indic alignment experiments.

The extension pipeline uses canonical 3-letter ISO 639-3 codes internally.
Two-letter codes and common names are accepted as aliases at input boundaries
only, so downstream configs, filenames, reports, and model metadata stay
consistent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Tuple

BRIDGE_LANGUAGE = "hin"


@dataclass(frozen=True)
class LanguageProfile:
    """Metadata needed by low-resource Indic alignment workflows."""

    code: str
    name: str
    script: str
    family: str
    aliases: Tuple[str, ...]
    bridge_language: str = BRIDGE_LANGUAGE
    low_resource: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if len(self.code) != 3 or not self.code.isalpha() or not self.code.islower():
            raise ValueError(f"LanguageProfile.code must be lowercase ISO 639-3: {self.code!r}")
        if self.bridge_language:
            if (
                len(self.bridge_language) != 3
                or not self.bridge_language.isalpha()
                or not self.bridge_language.islower()
            ):
                raise ValueError(
                    "LanguageProfile.bridge_language must be lowercase ISO 639-3: "
                    f"{self.bridge_language!r}"
                )


_PROFILES: Dict[str, LanguageProfile] = {
    "awa": LanguageProfile(
        code="awa",
        name="Awadhi",
        script="Devanagari",
        family="Indo-Aryan",
        aliases=("awa", "awadhi"),
        low_resource=True,
        notes="Hindi-bridge low-resource Indic variety.",
    ),
    "bho": LanguageProfile(
        code="bho",
        name="Bhojpuri",
        script="Devanagari",
        family="Indo-Aryan",
        aliases=("bho", "bh", "bhojpuri"),
        low_resource=True,
        notes="Primary low-resource target in current Bhaashik workflows.",
    ),
    "bra": LanguageProfile(
        code="bra",
        name="Braj",
        script="Devanagari",
        family="Indo-Aryan",
        aliases=("bra", "braj", "braj-bhasha", "brajbhasha"),
        low_resource=True,
        notes="Often close to Hindi; requires dialect-sensitive evaluation.",
    ),
    "mag": LanguageProfile(
        code="mag",
        name="Magahi",
        script="Devanagari",
        family="Indo-Aryan",
        aliases=("mag", "mg", "magahi"),
        low_resource=True,
        notes="Supported by existing marker-based discrimination data.",
    ),
    "mai": LanguageProfile(
        code="mai",
        name="Maithili",
        script="Devanagari",
        family="Indo-Aryan",
        aliases=("mai", "mt", "maithili"),
        low_resource=True,
        notes="Partially represented in some multilingual resources, but treated as low-resource.",
    ),
    "mwr": LanguageProfile(
        code="mwr",
        name="Marwari",
        script="Devanagari",
        family="Indo-Aryan",
        aliases=("mwr", "marwari"),
        low_resource=True,
        notes="Rajasthani cluster language; expect script and spelling variation.",
    ),
    "npi": LanguageProfile(
        code="npi",
        name="Nepali",
        script="Devanagari",
        family="Indo-Aryan",
        aliases=("npi", "ne", "nep", "nepali"),
        low_resource=True,
        notes="Use npi as the canonical ISO 639-3 code in this project.",
    ),
    "hin": LanguageProfile(
        code="hin",
        name="Hindi",
        script="Devanagari",
        family="Indo-Aryan",
        aliases=("hin", "hi", "hindi"),
        bridge_language="hin",
        low_resource=False,
        notes="Default bridge language for low-resource Indic alignment.",
    ),
    "eng": LanguageProfile(
        code="eng",
        name="English",
        script="Latin",
        family="Indo-European",
        aliases=("eng", "en", "english"),
        bridge_language="eng",
        low_resource=False,
    ),
    "ben": LanguageProfile(
        code="ben",
        name="Bengali",
        script="Bengali",
        family="Indo-Aryan",
        aliases=("ben", "bn", "bangla", "bengali"),
        low_resource=False,
    ),
    "urd": LanguageProfile(
        code="urd",
        name="Urdu",
        script="Arabic",
        family="Indo-Aryan",
        aliases=("urd", "ur", "urdu"),
        low_resource=False,
    ),
    "pan": LanguageProfile(
        code="pan",
        name="Punjabi",
        script="Gurmukhi",
        family="Indo-Aryan",
        aliases=("pan", "pa", "punjabi"),
        low_resource=False,
    ),
    "mar": LanguageProfile(
        code="mar",
        name="Marathi",
        script="Devanagari",
        family="Indo-Aryan",
        aliases=("mar", "mr", "marathi"),
        low_resource=False,
    ),
    "guj": LanguageProfile(
        code="guj",
        name="Gujarati",
        script="Gujarati",
        family="Indo-Aryan",
        aliases=("guj", "gu", "gujarati"),
        low_resource=False,
    ),
    "tam": LanguageProfile(
        code="tam",
        name="Tamil",
        script="Tamil",
        family="Dravidian",
        aliases=("tam", "ta", "tamil"),
        low_resource=False,
    ),
    "tel": LanguageProfile(
        code="tel",
        name="Telugu",
        script="Telugu",
        family="Dravidian",
        aliases=("tel", "te", "telugu"),
        low_resource=False,
    ),
    "kan": LanguageProfile(
        code="kan",
        name="Kannada",
        script="Kannada",
        family="Dravidian",
        aliases=("kan", "kn", "kannada"),
        low_resource=False,
    ),
    "mal": LanguageProfile(
        code="mal",
        name="Malayalam",
        script="Malayalam",
        family="Dravidian",
        aliases=("mal", "ml", "malayalam"),
        low_resource=False,
    ),
    "ory": LanguageProfile(
        code="ory",
        name="Odia",
        script="Odia",
        family="Indo-Aryan",
        aliases=("ory", "or", "ori", "odia", "oriya"),
        low_resource=False,
    ),
    "san": LanguageProfile(
        code="san",
        name="Sanskrit",
        script="Devanagari",
        family="Indo-Aryan",
        aliases=("san", "sa", "sanskrit"),
        low_resource=False,
    ),
}

SUPPORTED_INDIC_LANGUAGES: Tuple[str, ...] = tuple(sorted(_PROFILES))
LOW_RESOURCE_INDIC_LANGUAGES: Tuple[str, ...] = tuple(
    code for code in SUPPORTED_INDIC_LANGUAGES if _PROFILES[code].low_resource
)

_ALIASES: Dict[str, str] = {}
for _code, _profile in _PROFILES.items():
    for _alias in (_code, *_profile.aliases):
        normalized = _alias.strip().lower().replace("_", "-")
        if normalized in _ALIASES and _ALIASES[normalized] != _code:
            raise ValueError(
                f"Alias {normalized!r} maps to both {_ALIASES[normalized]!r} and {_code!r}"
            )
        _ALIASES[normalized] = _code


def canonical_code(lang: str) -> str:
    """Resolve a language code or name to a canonical ISO 639-3 code.

    Args:
        lang: ISO 639-3 code, two-letter alias, or supported language name.

    Raises:
        ValueError: If *lang* is not known to this registry.
    """
    if not lang or not lang.strip():
        raise ValueError("Language code must be a non-empty string")
    key = lang.strip().lower().replace("_", "-")
    try:
        return _ALIASES[key]
    except KeyError as exc:
        supported = ", ".join(SUPPORTED_INDIC_LANGUAGES)
        raise ValueError(f"Unknown language code or name: {lang!r}. Supported: {supported}") from exc


def get_profile(lang: str) -> LanguageProfile:
    """Return the language profile for *lang* after alias canonicalization."""
    return _PROFILES[canonical_code(lang)]


def all_aliases(lang: str) -> Tuple[str, ...]:
    """Return accepted aliases for *lang*, including its canonical code."""
    profile = get_profile(lang)
    aliases = (profile.code, *profile.aliases)
    return tuple(dict.fromkeys(aliases))


def is_low_resource_indic(lang: str) -> bool:
    """Return True if *lang* is a configured low-resource Indic target."""
    return get_profile(lang).low_resource


def iter_profiles() -> Iterable[LanguageProfile]:
    """Iterate over profiles in canonical-code order."""
    for code in SUPPORTED_INDIC_LANGUAGES:
        yield _PROFILES[code]


def alias_map() -> Mapping[str, str]:
    """Return a read-only-style copy of alias-to-canonical mappings."""
    return dict(_ALIASES)
