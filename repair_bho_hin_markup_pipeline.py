#!/usr/bin/env python3
"""Bhojpuri-Hindi markup corpus repair — convenience wrapper.

Delegates to the generalised ``repair_markup_pipeline.py`` with
pre-configured defaults for the bho-hin PV-BMM corpus.

Usage::

    # All parts (default):
    python repair_bho_hin_markup_pipeline.py

    # Dry-run:
    python repair_bho_hin_markup_pipeline.py --dry-run

    # Override paths:
    python repair_bho_hin_markup_pipeline.py \\
        --input-dir /path/to/markup \\
        --output-dir /path/to/output

For full options see repair_markup_pipeline.py or run with --help.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

_DEFAULT_INPUT = (
    PROJECT_ROOT
    / "input" / "PV-BMM-Plain-Text" / "plain-text"
    / "bho-hin" / "concat-with-markup"
)
_DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "repaired-markup"

# Inject defaults before handing off to the generic main()
_DEFAULTS = [
    "--src-lang", "bho",
    "--tgt-lang", "hin",
    "--input-dir", str(_DEFAULT_INPUT),
    "--output-dir", str(_DEFAULT_OUTPUT),
]

if __name__ == "__main__":
    # Prepend defaults; any user-supplied flags override them because
    # argparse uses the last value for repeated arguments.
    sys.argv = [sys.argv[0]] + _DEFAULTS + sys.argv[1:]

    from repair_markup_pipeline import main
    main()
