"""Lexicon TSV I/O.

Canonical TSV columns:
``src_word, tgt_word, score, src_lang, tgt_lang, source, metadata``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import csv
import json
from pathlib import Path
from typing import Iterable, List, Mapping

from bilingual_embeddings.indic.languages import canonical_code

LEXICON_COLUMNS = ("src_word", "tgt_word", "score", "src_lang", "tgt_lang", "source", "metadata")


@dataclass(frozen=True)
class LexiconEntry:
    """One bilingual seed-lexicon candidate."""

    src_word: str
    tgt_word: str
    score: float
    src_lang: str
    tgt_lang: str
    source: str = "unknown"
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "src_word", self.src_word.strip())
        object.__setattr__(self, "tgt_word", self.tgt_word.strip())
        object.__setattr__(self, "score", float(self.score))
        object.__setattr__(self, "src_lang", canonical_code(self.src_lang))
        object.__setattr__(self, "tgt_lang", canonical_code(self.tgt_lang))
        if not self.src_word or not self.tgt_word:
            raise ValueError("LexiconEntry words must be non-empty")

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.src_lang, self.tgt_lang, self.src_word, self.tgt_word)


def _metadata_to_text(metadata: Mapping[str, object]) -> str:
    if not metadata:
        return ""
    return json.dumps(dict(metadata), ensure_ascii=False, sort_keys=True)


def _metadata_from_text(text: str) -> Mapping[str, object]:
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}
    return value if isinstance(value, dict) else {"value": value}


def write_lexicon(entries: Iterable[LexiconEntry], path: str | Path) -> None:
    """Write lexicon entries as UTF-8 TSV with a header."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_entries = sorted(entries, key=lambda item: (-item.score, item.src_word, item.tgt_word))

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEXICON_COLUMNS, delimiter="\t")
        writer.writeheader()
        for entry in sorted_entries:
            writer.writerow(
                {
                    "src_word": entry.src_word,
                    "tgt_word": entry.tgt_word,
                    "score": f"{entry.score:.8f}",
                    "src_lang": entry.src_lang,
                    "tgt_lang": entry.tgt_lang,
                    "source": entry.source,
                    "metadata": _metadata_to_text(entry.metadata),
                }
            )


def read_lexicon(path: str | Path) -> List[LexiconEntry]:
    """Read canonical TSV lexicon entries."""
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8", newline="") as handle:
        sample = handle.readline()
        handle.seek(0)
        if sample.startswith("src_word\t"):
            reader = csv.DictReader(handle, delimiter="\t")
            return [
                LexiconEntry(
                    src_word=row["src_word"],
                    tgt_word=row["tgt_word"],
                    score=float(row.get("score") or 1.0),
                    src_lang=row["src_lang"],
                    tgt_lang=row["tgt_lang"],
                    source=row.get("source") or input_path.stem,
                    metadata=_metadata_from_text(row.get("metadata") or ""),
                )
                for row in reader
                if row.get("src_word") and row.get("tgt_word")
            ]

        entries: List[LexiconEntry] = []
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) < 4:
                continue
            src_word, tgt_word, src_lang, tgt_lang = row[:4]
            score = float(row[4]) if len(row) > 4 and row[4] else 1.0
            source = row[5] if len(row) > 5 and row[5] else input_path.stem
            entries.append(
                LexiconEntry(
                    src_word=src_word,
                    tgt_word=tgt_word,
                    score=score,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    source=source,
                )
            )
        return entries
