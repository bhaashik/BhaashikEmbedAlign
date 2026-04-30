"""Token candidate selection for low-resource tokenizer adaptation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import json
from typing import Iterable, List, Mapping, Sequence

from bilingual_embeddings.indic.languages import canonical_code
from bilingual_embeddings.indic.normalization import IndicNormalizationConfig, normalize_text
from bilingual_embeddings.lexicon.extract import tokenize_words
from bilingual_embeddings.lexicon.io import LexiconEntry, read_lexicon


@dataclass(frozen=True)
class TokenCandidate:
    """A proposed tokenizer token with provenance and score."""

    token: str
    score: float
    frequency: int
    language: str
    sources: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "token", self.token.strip())
        object.__setattr__(self, "score", float(self.score))
        object.__setattr__(self, "frequency", int(self.frequency))
        object.__setattr__(self, "language", canonical_code(self.language))
        if not self.token:
            raise ValueError("TokenCandidate.token must be non-empty")


@dataclass(frozen=True)
class TokenSelectionConfig:
    """Config for deterministic added-token selection."""

    language: str
    min_frequency: int = 2
    min_length: int = 2
    max_length: int = 40
    max_tokens: int | None = 5000
    normalize: bool = True
    include_lexicon_targets: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "language", canonical_code(self.language))
        if self.min_frequency < 1:
            raise ValueError("min_frequency must be >= 1")
        if self.min_length < 1:
            raise ValueError("min_length must be >= 1")
        if self.max_length < self.min_length:
            raise ValueError("max_length must be >= min_length")


def read_existing_vocab(path: str | Path | None) -> set[str]:
    """Read an existing vocabulary file with one token per line or JSON list/dict."""
    if path is None:
        return set()
    input_path = Path(path)
    text = input_path.read_text(encoding="utf-8")
    if input_path.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            return {str(key) for key in data}
        if isinstance(data, list):
            return {str(item) for item in data}
        raise ValueError("JSON vocabulary must be a list or object")
    return {line.strip().split()[0] for line in text.splitlines() if line.strip()}


def collect_token_counts(
    corpus_paths: Sequence[str | Path],
    config: TokenSelectionConfig,
) -> Counter[str]:
    """Collect normalized word-token counts from corpus files."""
    counts: Counter[str] = Counter()
    normalizer = IndicNormalizationConfig(config.language)
    for path in corpus_paths:
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                text = normalize_text(line, normalizer) if config.normalize else line.strip()
                counts.update(tokenize_words(text))
    return counts


def collect_lexicon_tokens(
    lexicon_entries: Iterable[LexiconEntry],
    language: str,
    *,
    include_targets: bool = False,
) -> Counter[str]:
    """Collect token counts from lexicon entries for a specific language."""
    code = canonical_code(language)
    counts: Counter[str] = Counter()
    for entry in lexicon_entries:
        if entry.src_lang == code:
            counts[entry.src_word] += 1
        if include_targets and entry.tgt_lang == code:
            counts[entry.tgt_word] += 1
    return counts


def select_token_candidates(
    counts: Mapping[str, int],
    config: TokenSelectionConfig,
    *,
    existing_vocab: Iterable[str] = (),
    lexicon_counts: Mapping[str, int] | None = None,
) -> List[TokenCandidate]:
    """Select added-token candidates from corpus and optional lexicon counts."""
    existing = set(existing_vocab)
    lex_counts = dict(lexicon_counts or {})
    candidates: List[TokenCandidate] = []

    for token, frequency in counts.items():
        if token in existing:
            continue
        if len(token) < config.min_length or len(token) > config.max_length:
            continue
        if frequency < config.min_frequency and token not in lex_counts:
            continue
        lexicon_bonus = lex_counts.get(token, 0)
        score = float(frequency + (2 * lexicon_bonus))
        sources = ["corpus"]
        if lexicon_bonus:
            sources.append("lexicon")
        candidates.append(
            TokenCandidate(
                token=token,
                score=score,
                frequency=frequency,
                language=config.language,
                sources=tuple(sources),
            )
        )

    for token, lexicon_frequency in lex_counts.items():
        if token in counts or token in existing:
            continue
        if len(token) < config.min_length or len(token) > config.max_length:
            continue
        candidates.append(
            TokenCandidate(
                token=token,
                score=float(2 * lexicon_frequency),
                frequency=0,
                language=config.language,
                sources=("lexicon",),
            )
        )

    candidates.sort(key=lambda item: (-item.score, -item.frequency, item.token))
    if config.max_tokens is not None:
        return candidates[: config.max_tokens]
    return candidates


def select_tokens_from_files(
    corpus_paths: Sequence[str | Path],
    config: TokenSelectionConfig,
    *,
    existing_vocab_path: str | Path | None = None,
    lexicon_paths: Sequence[str | Path] = (),
) -> List[TokenCandidate]:
    """Select token candidates from corpus files and optional lexicon TSV files."""
    counts = collect_token_counts(corpus_paths, config)
    lexicon_entries: List[LexiconEntry] = []
    for path in lexicon_paths:
        lexicon_entries.extend(read_lexicon(path))
    lexicon_counts = collect_lexicon_tokens(
        lexicon_entries,
        config.language,
        include_targets=config.include_lexicon_targets,
    )
    return select_token_candidates(
        counts,
        config,
        existing_vocab=read_existing_vocab(existing_vocab_path),
        lexicon_counts=lexicon_counts,
    )


def write_token_candidates(candidates: Iterable[TokenCandidate], path: str | Path) -> None:
    """Write selected tokens as JSONL for later checkpoint adaptation."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for candidate in candidates:
            handle.write(
                json.dumps(
                    {
                        "token": candidate.token,
                        "score": candidate.score,
                        "frequency": candidate.frequency,
                        "language": candidate.language,
                        "sources": list(candidate.sources),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )


def read_token_candidates(path: str | Path) -> List[TokenCandidate]:
    """Read token candidates written by :func:`write_token_candidates`."""
    candidates: List[TokenCandidate] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            candidates.append(
                TokenCandidate(
                    token=row["token"],
                    score=row["score"],
                    frequency=row["frequency"],
                    language=row["language"],
                    sources=tuple(row.get("sources", ())),
                )
            )
    return candidates
