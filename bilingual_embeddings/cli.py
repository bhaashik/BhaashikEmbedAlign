"""Top-level CLI dispatcher for BilingualEmbeddings.

Provides the script-first ``python -m bilingual_embeddings.cli <subcommand>``
command, the installed ``biembed <subcommand>`` compatibility command, and
re-exports individual entry-point functions consumed by
``pyproject.toml [project.scripts]``.

Available subcommands
---------------------
repair-corpus   Detect and repair noisy parallel corpora
langid          Identify the language of each line in a file
similarity      Compute bilingual sentence-pair cosine similarity
word-align      Neural word alignment using awesome-align (mBERT)
train           DAPT → NMT fine-tuning → alignment layer training (Song et al. 2020)
align           Learn a supervised mapping between paired embedding matrices
evaluate        Evaluate generated bilingual dictionaries
clean-corpus    Clean monolingual or parallel corpora with language ID
indic-normalize Normalize Indic corpora with ISO 639-3 language profiles
lexicon        Build and manage seed lexicons for alignment
anchors        Build bilingual embedding anchors from seed lexicons
tokenizer      Prepare tokenizer-extension candidates
merge-models   Merge two pretrained models into a bilingual initialization
joint-train    Joint bilingual MLM + cross-lingual alignment training
"""

import argparse
import sys

# Re-export actual CLI entry points (used directly by pyproject.toml scripts)
from bilingual_embeddings.corpus_repair_cli import repair_corpus_command  # noqa: F401
from bilingual_embeddings.langid_cli import langid_command  # noqa: F401
from bilingual_embeddings.similarity_cli import similarity_command  # noqa: F401
from bilingual_embeddings.word_align_cli import word_align_command  # noqa: F401
from bilingual_embeddings.alignment_cli import align_command  # noqa: F401
from bilingual_embeddings.evaluate_cli import evaluate_command  # noqa: F401
from bilingual_embeddings.clean_corpus_cli import clean_corpus_command  # noqa: F401
from bilingual_embeddings.indic_normalize_cli import indic_normalize_command  # noqa: F401
from bilingual_embeddings.lexicon_cli import lexicon_command  # noqa: F401
from bilingual_embeddings.anchors_cli import anchors_command  # noqa: F401
from bilingual_embeddings.tokenizer_cli import tokenizer_command  # noqa: F401
from bilingual_embeddings.merge_models_cli import merge_models_command  # noqa: F401
from bilingual_embeddings.joint_train_cli import joint_train_command  # noqa: F401


# ---------------------------------------------------------------------------
# be-train: implemented
# ---------------------------------------------------------------------------


def train_command() -> None:
    """Entry point for ``be-train``.

    Runs the full Song et al. (2020) adapted pipeline:
      1. Domain-Adaptive MLM Pre-Training (DAPT) on monolingual data
      2. NMT fine-tuning on parallel corpus
      3. Dedicated alignment layer + concentration loss training

    This command delegates to ``scripts/train_bilingual_transformer.py``'s
    argument parser. Prefer running that script directly for new workflows:
    ``python scripts/train_bilingual_transformer.py --help``.

    Example usage::

        # Use the parallel corpus for all phases
        python scripts/train_bilingual_transformer.py \\
            --corpus-src input/nllb-parallel/hi-mai/NLLB.hi-mai.mai \\
            --corpus-tgt input/nllb-parallel/hi-mai/NLLB.hi-mai.hi \\
            --use-parallel-for-training \\
            --pair mai-hin --phase all --device cuda

        # Smoke-test on CPU
        python scripts/train_bilingual_transformer.py \\
            --corpus-src input/nllb-parallel/hi-mai/NLLB.hi-mai.mai \\
            --corpus-tgt input/nllb-parallel/hi-mai/NLLB.hi-mai.hi \\
            --use-parallel-for-training \\
            --pair mai-hin --phase pretrain --pretrain-epochs 1 \\
            --max-train-samples 2000 --no-fp16
    """
    # Import the main() function from the pipeline script and run it.
    # sys.argv is already set to ['be-train', ...] by the dispatcher.
    try:
        import importlib.util
        from pathlib import Path

        script_path = Path(__file__).resolve().parent.parent / "scripts" / "train_bilingual_transformer.py"
        if script_path.exists():
            spec = importlib.util.spec_from_file_location(
                "train_bilingual_transformer", str(script_path)
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            # Replace program name so argparse shows 'be-train'
            sys.argv[0] = "be-train"
            mod.main()
        else:
            # Fallback: direct import (works when package is pip-installed)
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
            from scripts.train_bilingual_transformer import main as _train_main
            sys.argv[0] = "be-train"
            _train_main()
    except ImportError as exc:
        print(
            f"Error: could not load training pipeline: {exc}\n"
            "Make sure transformers and torch are installed:\n"
            "  pip install transformers torch",
            file=sys.stderr,
        )
        sys.exit(1)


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
        "Neural word alignment — local pipeline tool; use BhaashiPyAlign/bhaashik-align when installed",
        word_align_command,
    ),
    # Implemented
    "train": (
        "DAPT → NMT fine-tuning → alignment layer training (Song et al. 2020)",
        train_command,
    ),
    "align": (
        "Learn a supervised mapping between paired embedding matrices",
        align_command,
    ),
    "evaluate": (
        "Evaluate a generated bilingual dictionary",
        evaluate_command,
    ),
    "clean-corpus": (
        "Clean monolingual or parallel corpora using language ID",
        clean_corpus_command,
    ),
    "indic-normalize": (
        "Normalize Indic corpora using ISO 639-3 language profiles",
        indic_normalize_command,
    ),
    "lexicon": (
        "Build and manage seed lexicons for alignment",
        lexicon_command,
    ),
    "anchors": (
        "Build bilingual embedding anchors from seed lexicons",
        anchors_command,
    ),
    "tokenizer": (
        "Prepare tokenizer-extension candidates",
        tokenizer_command,
    ),
    "merge-models": (
        "Merge two pretrained models into a bilingual initialization (vocab union + embedding init)",
        merge_models_command,
    ),
    "joint-train": (
        "Joint bilingual MLM + cross-lingual alignment training (Zhang et al. style)",
        joint_train_command,
    ),
}


def main() -> None:
    """Entry point for the ``biembed`` top-level command."""
    parser = argparse.ArgumentParser(
        prog="biembed",
        description="BilingualEmbeddings toolkit for less-resourced languages.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Use 'biembed <subcommand> --help' for per-command options.\n"
            "Direct installed commands (biembed-align, biembed-evaluate, etc.) are equivalent.\n\n"
            "Script/module entry points:\n"
            "  python scripts/train_bilingual_transformer.py --help\n"
            "  python -m bilingual_embeddings.indic_normalize_cli --help\n"
            "  python -m bilingual_embeddings.lexicon_cli --help\n"
            "  python -m bilingual_embeddings.anchors_cli --help\n"
            "  python -m bilingual_embeddings.tokenizer_cli --help\n"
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
    sys.argv = [f"biembed {args.command}"] + remaining
    handler()


if __name__ == "__main__":
    main()
