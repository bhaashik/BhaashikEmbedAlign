"""Top-level CLI dispatcher for BilingualEmbeddings.

Provides the ``bilingual-embeddings`` command with subcommands, and
re-exports individual entry-point functions consumed by ``pyproject.toml``
``[project.scripts]``.
"""

import argparse
import sys

from bilingual_embeddings.corpus_repair_cli import repair_corpus_command  # noqa: F401


# ---------------------------------------------------------------------------
# Stubs for entry points that are not yet implemented
# ---------------------------------------------------------------------------


def _not_implemented(name: str) -> None:
    print(f"Error: '{name}' is not yet implemented.", file=sys.stderr)
    sys.exit(1)


def train_command() -> None:
    """Placeholder for ``be-train``."""
    _not_implemented("train")


def align_command() -> None:
    """Placeholder for ``be-align``."""
    _not_implemented("align")


def evaluate_command() -> None:
    """Placeholder for ``be-evaluate``."""
    _not_implemented("evaluate")


def clean_corpus_command() -> None:
    """Placeholder for ``be-clean-corpus``."""
    _not_implemented("clean-corpus")


# ---------------------------------------------------------------------------
# Top-level dispatcher
# ---------------------------------------------------------------------------

_SUBCOMMANDS = {
    "repair-corpus": (
        "Detect and repair corrupted parallel corpora",
        repair_corpus_command,
    ),
    "train": (
        "Train bilingual embeddings (not yet implemented)",
        train_command,
    ),
    "align": (
        "Align embeddings (not yet implemented)",
        align_command,
    ),
    "evaluate": (
        "Evaluate embeddings (not yet implemented)",
        evaluate_command,
    ),
    "clean-corpus": (
        "Clean corpus using language ID (not yet implemented)",
        clean_corpus_command,
    ),
}


def main() -> None:
    """Entry point for the ``bilingual-embeddings`` top-level command."""
    parser = argparse.ArgumentParser(
        prog="bilingual-embeddings",
        description="BilingualEmbeddings toolkit for less-resourced languages.",
    )
    sub = parser.add_subparsers(dest="command", title="commands")

    for name, (help_text, _) in _SUBCOMMANDS.items():
        sub.add_parser(name, help=help_text, add_help=False)

    # Parse only the first arg to pick the subcommand
    args, remaining = parser.parse_known_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    _, handler = _SUBCOMMANDS[args.command]

    # Replace sys.argv so the subcommand parser sees only its own args
    sys.argv = [f"bilingual-embeddings {args.command}"] + remaining
    handler()
