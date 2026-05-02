"""Checkpoint discovery helpers for long-running training stages."""

from __future__ import annotations

import re
from pathlib import Path

_CHECKPOINT_RE = re.compile(r"checkpoint-(?:epoch|step)?(\d+)$")


def find_latest_checkpoint(output_dir: str | Path) -> str | None:
    """Return the newest checkpoint directory inside *output_dir*.

    Supports Hugging Face ``checkpoint-123`` directories and this project's
    alignment ``checkpoint-epoch3`` directories. Returns ``None`` when no
    checkpoint directory exists.
    """
    root = Path(output_dir)
    if not root.exists():
        return None

    candidates: list[tuple[int, float, Path]] = []
    for path in root.iterdir():
        if not path.is_dir():
            continue
        match = _CHECKPOINT_RE.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path.stat().st_mtime, path))

    if not candidates:
        return None

    _number, _mtime, latest = max(candidates, key=lambda item: (item[0], item[1]))
    return str(latest)


def resolve_resume_checkpoint(
    resume_from_checkpoint: bool | str | None,
    output_dir: str | Path,
) -> str | bool | None:
    """Resolve a user resume option to a concrete checkpoint path.

    ``True`` means resume from the latest checkpoint in ``output_dir``.
    ``"latest"`` is treated like ``True``. Any other string is returned
    unchanged so callers can resume from an explicit path. Falsy values disable
    resume.
    """
    if not resume_from_checkpoint:
        return None
    if resume_from_checkpoint == "latest":
        return find_latest_checkpoint(output_dir)
    if isinstance(resume_from_checkpoint, str):
        return resume_from_checkpoint
    return find_latest_checkpoint(output_dir)
