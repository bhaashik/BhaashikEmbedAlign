"""Reader and writer for the BMM parallel corpus markup format.

File format:
  <<File_name=:[[Part-X/Bhojpuri_Files/N.txt]]>>           <- file boundary
  <<File_name=:[[Part-X/Bhojpuri_Files/N.txt]][PROBLEMATIC_PAIR]>> <- flagged pair
  sentence text                                             <- normal sentence
  ##:; sentence text                                        <- potentially misaligned
                                                            <- blank line = padding
Both the Bhojpuri and Hindi markup files always have identical line counts.
A ##:; prefix indicates the sentence may have alignment or correction issues.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BOUNDARY_PREFIX = "<<File_name=:[["
BOUNDARY_CLOSE = "]]"
BOUNDARY_SUFFIX = ">>"
PROB_PAIR_FLAG = "[PROBLEMATIC_PAIR]"
PROB_SENT_PREFIX = "##:; "


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class MarkupSentence:
    """A single aligned sentence pair from the markup corpus."""
    line_number: int          # 1-based within the file pair
    bho_text: Optional[str]   # None if this is a padding blank line
    hin_text: Optional[str]   # None if this is a padding blank line
    is_flagged: bool = False  # True if ##:; prefix on either side


@dataclass
class MarkupFilePair:
    """All sentences belonging to one Bhojpuri–Hindi file pair."""
    pair_id: int
    bho_file: str             # relative path, e.g. "Part-1/Bhojpuri_Files/8_bho.txt"
    hin_file: str             # relative path, e.g. "Part-1/Hindi_Files/8_hin.txt"
    is_problematic_pair: bool  # [PROBLEMATIC_PAIR] was on the boundary line
    sentences: List[MarkupSentence] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def valid_pairs(self) -> List[Tuple[str, str]]:
        """Non-padding, non-empty sentence pairs."""
        return [
            (s.bho_text, s.hin_text)
            for s in self.sentences
            if s.bho_text and s.hin_text
        ]

    @property
    def flagged_pairs(self) -> List[MarkupSentence]:
        """Sentences flagged with ##:; (potentially misaligned)."""
        return [s for s in self.sentences if s.is_flagged]

    @property
    def sentence_count(self) -> int:
        return len([s for s in self.sentences if s.bho_text or s.hin_text])


@dataclass
class MarkupCorpus:
    """Complete parsed markup corpus for one Part."""
    part: str
    bho_file_path: Path
    hin_file_path: Path
    file_pairs: List[MarkupFilePair] = field(default_factory=list)

    @property
    def total_sentence_slots(self) -> int:
        return sum(len(p.sentences) for p in self.file_pairs)

    @property
    def total_valid_pairs(self) -> int:
        return sum(len(p.valid_pairs) for p in self.file_pairs)

    @property
    def total_flagged(self) -> int:
        return sum(len(p.flagged_pairs) for p in self.file_pairs)

    @property
    def problematic_pair_count(self) -> int:
        return sum(1 for p in self.file_pairs if p.is_problematic_pair)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def _parse_boundary(line: str) -> Optional[Tuple[str, bool]]:
    """Parse a ``<<File_name=:[[path]][PROBLEMATIC_PAIR]>>`` boundary line.

    Returns ``(file_path, is_problematic)`` or ``None`` if not a boundary.
    """
    stripped = line.strip()
    if not stripped.startswith(BOUNDARY_PREFIX):
        return None
    if not stripped.endswith(BOUNDARY_SUFFIX):
        return None

    # Remove outer delimiters: <<File_name=:[[ ... >>
    inner = stripped[len(BOUNDARY_PREFIX):-len(BOUNDARY_SUFFIX)]

    is_problematic = PROB_PAIR_FLAG in inner
    if is_problematic:
        inner = inner.replace(PROB_PAIR_FLAG, "")

    # Remove closing ]]
    file_path = inner
    if file_path.endswith(BOUNDARY_CLOSE):
        file_path = file_path[: -len(BOUNDARY_CLOSE)]

    return file_path.strip(), is_problematic


def parse_markup_files(bho_path: Path, hin_path: Path, part: str) -> MarkupCorpus:
    """Parse a pair of markup files into a :class:`MarkupCorpus`.

    Both files must have identical line counts.

    Args:
        bho_path: Path to the Bhojpuri markup file (.bho.txt)
        hin_path: Path to the Hindi markup file (.hi.txt)
        part:     Part label, e.g. ``"Part-1"``

    Returns:
        Parsed :class:`MarkupCorpus`
    """
    with open(bho_path, "r", encoding="utf-8") as f:
        bho_lines = f.read().splitlines()
    with open(hin_path, "r", encoding="utf-8") as f:
        hin_lines = f.read().splitlines()

    if len(bho_lines) != len(hin_lines):
        raise ValueError(
            f"Line count mismatch: {bho_path.name}={len(bho_lines)}, "
            f"{hin_path.name}={len(hin_lines)}"
        )

    corpus = MarkupCorpus(part=part, bho_file_path=bho_path, hin_file_path=hin_path)

    current_pair: Optional[MarkupFilePair] = None
    pair_id = 0
    line_number = 0

    for bho_line, hin_line in zip(bho_lines, hin_lines):
        bho_bd = _parse_boundary(bho_line)
        hin_bd = _parse_boundary(hin_line)

        if bho_bd is not None and hin_bd is not None:
            # Save completed pair
            if current_pair is not None:
                corpus.file_pairs.append(current_pair)

            pair_id += 1
            bho_file_rel, bho_prob = bho_bd
            hin_file_rel, hin_prob = hin_bd

            current_pair = MarkupFilePair(
                pair_id=pair_id,
                bho_file=bho_file_rel,
                hin_file=hin_file_rel,
                is_problematic_pair=bho_prob or hin_prob,
            )
            line_number = 0
            continue

        if current_pair is None:
            continue

        line_number += 1

        bho_flagged = bho_line.startswith(PROB_SENT_PREFIX)
        hin_flagged = hin_line.startswith(PROB_SENT_PREFIX)

        bho_text = bho_line[len(PROB_SENT_PREFIX):] if bho_flagged else bho_line
        hin_text = hin_line[len(PROB_SENT_PREFIX):] if hin_flagged else hin_line

        # Blank lines are padding entries
        bho_val: Optional[str] = bho_text if bho_text.strip() else None
        hin_val: Optional[str] = hin_text if hin_text.strip() else None

        current_pair.sentences.append(
            MarkupSentence(
                line_number=line_number,
                bho_text=bho_val,
                hin_text=hin_val,
                is_flagged=bho_flagged or hin_flagged,
            )
        )

    if current_pair is not None:
        corpus.file_pairs.append(current_pair)

    return corpus


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

def write_markup_files(
    file_pairs: List[MarkupFilePair],
    bho_out: Path,
    hin_out: Path,
    mark_flagged: bool = False,
) -> None:
    """Serialise a list of :class:`MarkupFilePair` back to the markup format.

    Args:
        file_pairs:   File pairs to write (may be a repaired version)
        bho_out:      Output path for the Bhojpuri side
        hin_out:      Output path for the Hindi side
        mark_flagged: If True, add ``##:; `` prefix to sentences whose
                      ``is_flagged`` attribute is still set
    """
    bho_lines: List[str] = []
    hin_lines: List[str] = []

    for fp in file_pairs:
        flag = PROB_PAIR_FLAG if fp.is_problematic_pair else ""
        bho_lines.append(f"{BOUNDARY_PREFIX}{fp.bho_file}{BOUNDARY_CLOSE}{flag}{BOUNDARY_SUFFIX}")
        hin_lines.append(f"{BOUNDARY_PREFIX}{fp.hin_file}{BOUNDARY_CLOSE}{flag}{BOUNDARY_SUFFIX}")

        for sent in fp.sentences:
            bho_text = sent.bho_text or ""
            hin_text = sent.hin_text or ""

            if mark_flagged and sent.is_flagged:
                bho_lines.append(PROB_SENT_PREFIX + bho_text if bho_text else "")
                hin_lines.append(PROB_SENT_PREFIX + hin_text if hin_text else "")
            else:
                bho_lines.append(bho_text)
                hin_lines.append(hin_text)

    bho_out.parent.mkdir(parents=True, exist_ok=True)
    hin_out.parent.mkdir(parents=True, exist_ok=True)

    bho_out.write_text("\n".join(bho_lines) + "\n", encoding="utf-8")
    hin_out.write_text("\n".join(hin_lines) + "\n", encoding="utf-8")
