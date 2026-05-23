"""Indic text normalization for low-resource alignment workflows.

This module intentionally stays lightweight: it uses only the Python standard
library and the project language-profile registry. It is designed for corpus
preparation before lexicon extraction, tokenizer adaptation, and MLM/TLM
training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import unicodedata
from typing import Dict, Iterable, Iterator, List, Mapping, Tuple

from bilingual_embeddings.indic.languages import canonical_code, get_profile

_ZERO_WIDTH = {
    "\ufeff",  # byte-order mark
    "\u200b",  # zero-width space
    "\u200c",  # zero-width non-joiner
    "\u200d",  # zero-width joiner
    "\u2060",  # word joiner
}

_PUNCT_TRANSLATION = str.maketrans(
    {
        "\u00a0": " ",
        "\u1680": " ",
        "\u2000": " ",
        "\u2001": " ",
        "\u2002": " ",
        "\u2003": " ",
        "\u2004": " ",
        "\u2005": " ",
        "\u2006": " ",
        "\u2007": " ",
        "\u2008": " ",
        "\u2009": " ",
        "\u200a": " ",
        "\u202f": " ",
        "\u205f": " ",
        "\u3000": " ",
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "–": "-",
        "—": "-",
        "−": "-",
        "…": "...",
        "｡": "।",
        "।": "।",
    }
)

_DEVANAGARI_DIGITS = str.maketrans(
    {
        "०": "0",
        "१": "1",
        "२": "2",
        "३": "3",
        "४": "4",
        "५": "5",
        "६": "6",
        "७": "7",
        "८": "8",
        "९": "9",
    }
)

_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([।॥,;:!?])")
_SPACE_AFTER_PUNCT_RE = re.compile(r"([।॥,;:!?])(?=\S)")


@dataclass(frozen=True)
class IndicNormalizationConfig:
    """Options for deterministic Indic corpus normalization."""

    language: str
    unicode_form: str = "NFC"
    strip_zero_width: bool = True
    strip_control_chars: bool = True
    normalize_punctuation: bool = True
    normalize_digits: bool = True
    collapse_whitespace: bool = True
    strip: bool = True
    spelling_replacements: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        canonical = canonical_code(self.language)
        object.__setattr__(self, "language", canonical)
        if self.unicode_form not in {"NFC", "NFKC", "NFD", "NFKD"}:
            raise ValueError(f"Unsupported unicode normalization form: {self.unicode_form!r}")


@dataclass(frozen=True)
class NormalizationStats:
    """Line-level normalization statistics."""

    total: int = 0
    changed: int = 0
    empty_input: int = 0
    empty_output: int = 0

    def as_dict(self) -> Dict[str, int]:
        return {
            "total": self.total,
            "changed": self.changed,
            "empty_input": self.empty_input,
            "empty_output": self.empty_output,
        }


def _strip_control_chars(text: str) -> str:
    return "".join(
        char
        for char in text
        if unicodedata.category(char)[0] != "C" or char in {"\n", "\t", "\r"}
    )


def normalize_text(text: str, config: IndicNormalizationConfig | str) -> str:
    """Normalize a single text string.

    Args:
        text: Input text.
        config: Normalization config or language code.

    Returns:
        Normalized text.
    """
    if isinstance(config, str):
        config = IndicNormalizationConfig(language=config)

    if text is None:
        text = ""

    normalized = unicodedata.normalize(config.unicode_form, str(text))

    if config.strip_zero_width:
        for char in _ZERO_WIDTH:
            normalized = normalized.replace(char, "")

    if config.strip_control_chars:
        normalized = _strip_control_chars(normalized)

    if config.normalize_punctuation:
        normalized = normalized.translate(_PUNCT_TRANSLATION)
        normalized = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", normalized)
        normalized = _SPACE_AFTER_PUNCT_RE.sub(r"\1 ", normalized)

    if config.normalize_digits:
        normalized = normalized.translate(_DEVANAGARI_DIGITS)

    for source, target in config.spelling_replacements.items():
        normalized = normalized.replace(source, target)

    if config.collapse_whitespace:
        normalized = _SPACE_RE.sub(" ", normalized)

    if config.strip:
        normalized = normalized.strip()

    return normalized


def normalize_lines(
    lines: Iterable[str],
    config: IndicNormalizationConfig | str,
    *,
    keep_empty: bool = False,
) -> Tuple[List[str], NormalizationStats]:
    """Normalize an iterable of corpus lines."""
    output: List[str] = []
    total = changed = empty_input = empty_output = 0

    for line in lines:
        total += 1
        raw = line.rstrip("\n\r")
        empty_probe = raw
        for char in _ZERO_WIDTH:
            empty_probe = empty_probe.replace(char, "")
        if not empty_probe.strip():
            empty_input += 1
        normalized = normalize_text(raw, config)
        if normalized != raw:
            changed += 1
        if not normalized:
            empty_output += 1
            if not keep_empty:
                continue
        output.append(normalized)

    return output, NormalizationStats(
        total=total,
        changed=changed,
        empty_input=empty_input,
        empty_output=empty_output,
    )


def iter_normalized_lines(
    lines: Iterable[str],
    config: IndicNormalizationConfig | str,
    *,
    keep_empty: bool = False,
) -> Iterator[str]:
    """Yield normalized lines without collecting them in memory."""
    for line in lines:
        raw = line.rstrip("\n\r")
        normalized = normalize_text(raw, config)
        if normalized or keep_empty:
            yield normalized


def normalize_file(
    input_path: str | Path,
    output_path: str | Path,
    config: IndicNormalizationConfig | str,
    *,
    keep_empty: bool = False,
) -> NormalizationStats:
    """Normalize a UTF-8 text file line-by-line."""
    input_file = Path(input_path)
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with input_file.open("r", encoding="utf-8") as src:
        lines, stats = normalize_lines(src, config, keep_empty=keep_empty)

    with output_file.open("w", encoding="utf-8") as tgt:
        for line in lines:
            tgt.write(line + "\n")

    return stats


def normalize_parallel_pair(
    source_text: str,
    target_text: str,
    source_config: IndicNormalizationConfig | str,
    target_config: IndicNormalizationConfig | str,
) -> Tuple[str, str]:
    """Normalize one source/target sentence pair."""
    return normalize_text(source_text, source_config), normalize_text(target_text, target_config)


def language_summary(lang: str) -> Dict[str, str | bool]:
    """Return a compact profile summary for logs, metadata, and CLIs."""
    profile = get_profile(lang)
    return {
        "code": profile.code,
        "name": profile.name,
        "script": profile.script,
        "family": profile.family,
        "bridge_language": profile.bridge_language,
        "low_resource": profile.low_resource,
    }
