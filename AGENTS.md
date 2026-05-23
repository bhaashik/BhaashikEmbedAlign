# AGENTS.md

This file provides guidance to Codex CLI and other AI coding agents working in this repository.

## Project Purpose

BilingualEmbeddings builds bilingual word embeddings for low-resource Indic language pairs
(Bhojpuri–Hindi, Maithili–Hindi, Magahi–Hindi). The framework covers word alignment, bilingual
dictionary induction, corpus repair, language identification, and cross-lingual transfer.

## Repository Layout

```
pyproject.toml          — single source of truth for build, deps, and tool config
src/
  bilingual_embeddings/ — implementation package (all real code lives here)
  biembed/              — canonical short alias (redirects __path__ to bilingual_embeddings/)
  bhaashik/             — shared Bhaashik namespace package (pkgutil.extend_path)
    embeddings/         — BhaashikKit public surface (redirects to bilingual_embeddings/)
tests/                  — pytest test suite (mirrors src/ subpackage layout)
scripts/                — evaluation and training helper scripts
docs/                   — user-facing guides and reference docs
notebooks/              — Jupyter notebooks (word alignment, embeddings)
scratch/
  legacy_code/          — retired code kept for historical reference
  legacy_docs/          — retired planning and session documents
```

## Package Aliases

All aliases resolve to the same implementation in `src/bilingual_embeddings/`:

| Import | Use when |
|---|---|
| `from biembed import Config, EmbeddingPipeline` | All new code |
| `from bhaashik.embeddings import Config` | BhaashikKit ecosystem integration |
| `from bilingual_embeddings import Config` | Internal imports and tests |

`bi_embed` has been retired — do not introduce new imports from it.

## Build and Test Commands

```bash
# Install in development mode
pip install -e ".[dev]"

# Run all tests
pytest

# Run a specific file
pytest tests/test_config.py -v

# Skip slow/model-download tests
pytest -m "not slow and not requires_model"

# Code quality
black src/ tests/
flake8 src/ tests/
mypy src/
```

## CLI Entry Points (biembed-* prefix only)

```bash
biembed                    # top-level dispatcher
biembed-train              # Song et al. (2020) training pipeline
biembed-align              # learn linear/orthogonal embedding mapping
biembed-word-align         # neural word alignment (awesome-align/mBERT)
biembed-repair-corpus      # clean noisy parallel corpora
biembed-langid             # per-line language identification
biembed-similarity         # bilingual sentence-pair similarity
biembed-evaluate           # evaluate bilingual dictionaries
biembed-clean-corpus       # filter corpora by language ID
biembed-indic-normalize    # Indic script normalisation
biembed-tokenizer          # tokenizer adaptation
biembed-lexicon            # lexicon extraction
biembed-anchors            # anchor word extraction
biembed-merge-models       # merge bilingual models
biembed-joint-train        # joint training pipeline
```

`be-*` and `bhaashik-*` command prefixes are retired.

## Key Sibling Package

**BhaashikPyAlign** lives at `../BhaashikPyAlign/` (sibling directory). It provides A3.final
I/O for GIZA++/mgiza++ alignment files. `bilingual_embeddings/alignment/null_align.py` imports
it via `sys.path` injection when not pip-installed (requires Python ≥3.12; this project uses 3.10).

## Important Conventions

- All new code goes in `src/bilingual_embeddings/`; aliases pick it up automatically.
- Distribution name uses hyphens (`bilingual-embeddings`); package name uses underscores (`bilingual_embeddings`).
- `pyproject.toml` is the single build configuration; `requirements*.txt` and `setup.py` are retired.
- Pytest marker `requires_bhaashipyalign` skips tests that need BhaashikPyAlign when unavailable.
- `BHAASHIK_ALIGN_AVAILABLE` flag in `null_align.py` gates A3.final functionality.
