"""Translation Language Modeling (TLM) data helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

from bilingual_embeddings.indic.languages import canonical_code
from bilingual_embeddings.indic.normalization import IndicNormalizationConfig, normalize_text


@dataclass(frozen=True)
class TLMExample:
    """One normalized source/target pair represented as a TLM text sequence."""

    src_text: str
    tgt_text: str
    src_lang: str
    tgt_lang: str
    text: str


def read_parallel_lines(source_path: str | Path, target_path: str | Path) -> tuple[List[str], List[str]]:
    """Read aligned UTF-8 source/target files and validate line counts."""
    src_lines = Path(source_path).read_text(encoding="utf-8").splitlines()
    tgt_lines = Path(target_path).read_text(encoding="utf-8").splitlines()
    if len(src_lines) != len(tgt_lines):
        raise ValueError("Source and target files must have the same number of lines")
    return src_lines, tgt_lines


def build_tlm_examples(
    source_lines: Iterable[str],
    target_lines: Iterable[str],
    *,
    src_lang: str,
    tgt_lang: str,
    separator: str = " [SEP] ",
    normalize: bool = True,
    max_samples: int | None = None,
) -> List[TLMExample]:
    """Build TLM examples from aligned sentence pairs."""
    src_code = canonical_code(src_lang)
    tgt_code = canonical_code(tgt_lang)
    src_norm = IndicNormalizationConfig(src_code)
    tgt_norm = IndicNormalizationConfig(tgt_code)
    examples: List[TLMExample] = []

    for raw_src, raw_tgt in zip(source_lines, target_lines):
        src = normalize_text(raw_src, src_norm) if normalize else raw_src.strip()
        tgt = normalize_text(raw_tgt, tgt_norm) if normalize else raw_tgt.strip()
        if not src or not tgt:
            continue
        examples.append(
            TLMExample(
                src_text=src,
                tgt_text=tgt,
                src_lang=src_code,
                tgt_lang=tgt_code,
                text=f"{src}{separator}{tgt}",
            )
        )
        if max_samples is not None and len(examples) >= max_samples:
            break

    return examples


def build_tlm_texts(
    source_lines: Iterable[str],
    target_lines: Iterable[str],
    *,
    src_lang: str,
    tgt_lang: str,
    separator: str = " [SEP] ",
    normalize: bool = True,
    max_samples: int | None = None,
) -> List[str]:
    """Return concatenated TLM texts for tokenizers that do not expose pair encoding."""
    return [
        example.text
        for example in build_tlm_examples(
            source_lines,
            target_lines,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            separator=separator,
            normalize=normalize,
            max_samples=max_samples,
        )
    ]


def mix_mlm_tlm_texts(
    mlm_texts: Sequence[str],
    tlm_texts: Sequence[str],
    *,
    tlm_probability: float = 0.5,
) -> List[str]:
    """Deterministically mix MLM and TLM text streams.

    The method avoids random sampling so tests and training metadata remain
    reproducible. TLM examples are inserted every N examples according to the
    requested probability, with edge cases mapping to pure MLM or pure TLM.
    """
    if not 0.0 <= tlm_probability <= 1.0:
        raise ValueError("tlm_probability must be in [0, 1].")
    if tlm_probability == 0.0:
        return list(mlm_texts)
    if tlm_probability == 1.0:
        return list(tlm_texts)
    if not mlm_texts:
        return list(tlm_texts)
    if not tlm_texts:
        return list(mlm_texts)

    mixed: List[str] = []
    mlm_index = 0
    tlm_index = 0
    period = max(1, round(1.0 / tlm_probability))

    while mlm_index < len(mlm_texts) or tlm_index < len(tlm_texts):
        should_add_tlm = (len(mixed) + 1) % period == 0
        if should_add_tlm and tlm_index < len(tlm_texts):
            mixed.append(tlm_texts[tlm_index])
            tlm_index += 1
        elif mlm_index < len(mlm_texts):
            mixed.append(mlm_texts[mlm_index])
            mlm_index += 1
        elif tlm_index < len(tlm_texts):
            mixed.append(tlm_texts[tlm_index])
            tlm_index += 1

    return mixed
