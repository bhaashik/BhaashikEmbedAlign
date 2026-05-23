"""Extract seed lexicon candidates from parallel text."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Iterable, List, Sequence

from bilingual_embeddings.indic.languages import canonical_code
from bilingual_embeddings.indic.normalization import IndicNormalizationConfig, normalize_text
from bilingual_embeddings.lexicon.io import LexiconEntry

_TOKEN_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)


@dataclass(frozen=True)
class ExtractionConfig:
    """Config for deterministic corpus-based seed lexicon extraction."""

    src_lang: str
    tgt_lang: str
    min_count: int = 1
    min_score: float = 0.0
    max_sentence_tokens: int = 80
    max_pairs: int | None = None
    source_name: str = "parallel"
    normalize: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "src_lang", canonical_code(self.src_lang))
        object.__setattr__(self, "tgt_lang", canonical_code(self.tgt_lang))
        if self.min_count < 1:
            raise ValueError("min_count must be >= 1")
        if self.max_sentence_tokens < 1:
            raise ValueError("max_sentence_tokens must be >= 1")


def tokenize_words(text: str) -> List[str]:
    """Tokenize text into word-like tokens for lexicon mining."""
    return _TOKEN_RE.findall(text)


def _position_weight(src_index: int, tgt_index: int, src_len: int, tgt_len: int) -> float:
    if src_len <= 1 or tgt_len <= 1:
        return 1.0
    src_pos = src_index / (src_len - 1)
    tgt_pos = tgt_index / (tgt_len - 1)
    return 1.0 / (1.0 + abs(src_pos - tgt_pos))


def extract_from_parallel(
    source_lines: Iterable[str],
    target_lines: Iterable[str],
    config: ExtractionConfig,
) -> List[LexiconEntry]:
    """Extract scored word-pair candidates from aligned sentence pairs."""
    src_freq: Counter[str] = Counter()
    tgt_freq: Counter[str] = Counter()
    pair_weight: Counter[tuple[str, str]] = Counter()
    pair_count: Counter[tuple[str, str]] = Counter()
    sentences = 0

    src_norm = IndicNormalizationConfig(config.src_lang)
    tgt_norm = IndicNormalizationConfig(config.tgt_lang)

    for raw_src, raw_tgt in zip(source_lines, target_lines):
        sentences += 1
        src_text = normalize_text(raw_src, src_norm) if config.normalize else raw_src.strip()
        tgt_text = normalize_text(raw_tgt, tgt_norm) if config.normalize else raw_tgt.strip()
        src_tokens = tokenize_words(src_text)
        tgt_tokens = tokenize_words(tgt_text)
        if not src_tokens or not tgt_tokens:
            continue
        if len(src_tokens) > config.max_sentence_tokens or len(tgt_tokens) > config.max_sentence_tokens:
            continue

        src_freq.update(set(src_tokens))
        tgt_freq.update(set(tgt_tokens))

        for src_index, src_word in enumerate(src_tokens):
            for tgt_index, tgt_word in enumerate(tgt_tokens):
                key = (src_word, tgt_word)
                pair_count[key] += 1
                pair_weight[key] += _position_weight(
                    src_index,
                    tgt_index,
                    len(src_tokens),
                    len(tgt_tokens),
                )

    entries: List[LexiconEntry] = []
    for (src_word, tgt_word), weighted_count in pair_weight.items():
        count = pair_count[(src_word, tgt_word)]
        if count < config.min_count:
            continue
        denom = math.sqrt(src_freq[src_word] * tgt_freq[tgt_word])
        score = float(weighted_count / denom) if denom else 0.0
        if score < config.min_score:
            continue
        entries.append(
            LexiconEntry(
                src_word=src_word,
                tgt_word=tgt_word,
                score=score,
                src_lang=config.src_lang,
                tgt_lang=config.tgt_lang,
                source=config.source_name,
                metadata={
                    "count": count,
                    "src_freq": src_freq[src_word],
                    "tgt_freq": tgt_freq[tgt_word],
                    "sentences": sentences,
                },
            )
        )

    entries.sort(key=lambda item: (-item.score, item.src_word, item.tgt_word))
    if config.max_pairs is not None:
        return entries[: config.max_pairs]
    return entries


def extract_from_parallel_files(
    source_path: str,
    target_path: str,
    config: ExtractionConfig,
) -> List[LexiconEntry]:
    """Read aligned UTF-8 files and extract lexicon entries."""
    with open(source_path, "r", encoding="utf-8") as src, open(
        target_path,
        "r",
        encoding="utf-8",
    ) as tgt:
        source_lines = src.readlines()
        target_lines = tgt.readlines()
    if len(source_lines) != len(target_lines):
        raise ValueError("Source and target files must have the same number of lines")
    return extract_from_parallel(source_lines, target_lines, config)
