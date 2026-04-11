"""Top-level CLI dispatcher for BilingualEmbeddings (``bilingual-embeddings``).

Provides the main ``bilingual-embeddings <subcommand>`` command and re-exports
individual entry-point functions consumed by ``pyproject.toml [project.scripts]``.

Available subcommands
---------------------
repair-corpus   Detect and repair noisy parallel corpora
langid          Identify the language of each line in a file
similarity      Compute bilingual sentence-pair cosine similarity
word-align      Neural word alignment using awesome-align (mBERT)
train           Train bilingual embeddings (not yet implemented)
align           Align embeddings (not yet implemented)
evaluate        Evaluate embeddings (not yet implemented)
clean-corpus    Clean corpus with language ID (not yet implemented)
"""

import argparse
import sys

# Re-export actual CLI entry points (used directly by pyproject.toml scripts)
from bilingual_embeddings.corpus_repair_cli import repair_corpus_command  # noqa: F401
from bilingual_embeddings.langid_cli import langid_command  # noqa: F401
from bilingual_embeddings.similarity_cli import similarity_command  # noqa: F401
from bilingual_embeddings.word_align_cli import word_align_command  # noqa: F401


# ---------------------------------------------------------------------------
# Stubs for not-yet-implemented entry points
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
    # Fully implemented
    "repair-corpus": (
        "Detect and repair corrupted parallel corpora",
        repair_corpus_command,
    ),
    "langid": (
        "Identify the language of each input line",
        langid_command,
    ),
    "similarity": (
        "Compute bilingual sentence-pair cosine similarity (LaBSE or FastText+Procrustes)",
        similarity_command,
    ),
    "word-align": (
        "Neural word alignment using awesome-align (aneuraz/awesome-align-with-co)",
        word_align_command,
    ),
    # Stubs — not yet implemented
    "train": (
        "Train bilingual embeddings [not yet implemented]",
        train_command,
    ),
    "align": (
        "Align embeddings [not yet implemented]",
        align_command,
    ),
    "evaluate": (
        "Evaluate embeddings [not yet implemented]",
        evaluate_command,
    ),
    "clean-corpus": (
        "Clean corpus using language ID [not yet implemented]",
        clean_corpus_command,
    ),
}


def main() -> None:
    """Entry point for the ``bilingual-embeddings`` top-level command."""
    parser = argparse.ArgumentParser(
        prog="bilingual-embeddings",
        description="BilingualEmbeddings toolkit for less-resourced languages.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Use 'bilingual-embeddings <subcommand> --help' for subcommand options.\n\n"
            "Direct entry points (equivalent to subcommands):\n"
            "  be-langid       Language identification\n"
            "  be-similarity   Bilingual sentence similarity\n"
            "  be-word-align   Neural word alignment\n"
            "  be-repair-corpus Parallel corpus repair\n"
        ),
    )
    sub = parser.add_subparsers(dest="command", title="subcommands")

    for name, (help_text, _) in _SUBCOMMANDS.items():
        sub.add_parser(name, help=help_text, add_help=False)

    # Parse only the first arg to pick the subcommand
    args, remaining = parser.parse_known_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command not in _SUBCOMMANDS:
        print(f"Error: unknown subcommand '{args.command}'.", file=sys.stderr)
        parser.print_help()
        sys.exit(1)

    _, handler = _SUBCOMMANDS[args.command]

    # Replace sys.argv so the subcommand parser sees only its own args
    sys.argv = [f"bilingual-embeddings {args.command}"] + remaining
    handler()
