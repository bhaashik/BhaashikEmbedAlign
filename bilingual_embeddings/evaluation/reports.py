"""JSON and Markdown report helpers for experiment summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping


def write_json_report(report: Mapping[str, object], path: str | Path) -> None:
    """Write a deterministic JSON report."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(report), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def markdown_report(title: str, sections: Mapping[str, Mapping[str, object]]) -> str:
    """Render metric sections as a compact Markdown report."""
    lines = [f"# {title}", ""]
    for section, metrics in sections.items():
        lines.extend([f"## {section}", "", "| Metric | Value |", "| --- | --- |"])
        for key, value in sorted(metrics.items()):
            lines.append(f"| `{key}` | {value} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_markdown_report(
    title: str,
    sections: Mapping[str, Mapping[str, object]],
    path: str | Path,
) -> None:
    """Write a Markdown metric report."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown_report(title, sections), encoding="utf-8")
