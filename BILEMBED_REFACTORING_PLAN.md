# BhaashikKit-Aligned Refactoring Plan — BilingualEmbeddings

Date: 2026-04-30

This plan adapts the BhaashikKit ecosystem conventions (documented in
`BHAASHIKKIT_REFACTORING_PLAN.md`, written for BhaashikLowsResLangTrans) to
BilingualEmbeddings. The analogue mapping is:

| LRL-Trans concept | This project |
|---|---|
| `bhaashik.trans` (public) | `bhaashik.embeddings` |
| `bhaashik.lowres_lang_trans` (compat) | `bilingual_embeddings` |
| `biembed` (canonical short alias) | `biembed` (identical) |

---

## Orientation: What Exists vs. What the Plan Requires

### Current import aliases

| Package | Type | Status |
|---|---|---|
| `bilingual_embeddings` | Implementation | Stable, fully functional |
| `biembed` | Canonical short alias (lazy `__path__` redirect) | Working, used in examples |
| `bi_embed` | Compatibility alias (`import biembed as _biembed; from biembed import *`) | Tested |
| `bhaashik.embeddings` | BhaashikKit public surface | Lazy shim, tested |
| `bhaashik` | Namespace package (`extend_path`) | Correct |

### Current CLI naming

| Prefix family | Commands | Notes |
|---|---|---|
| `biembed` | `biembed`, `biembed-train`, `biembed-repair-corpus`, `biembed-langid`, `biembed-similarity`, `biembed-word-align`, `biembed-align`, `biembed-evaluate`, `biembed-clean-corpus` | Primary research/dev interface |
| `be-` | `be-train`, `be-align`, `be-evaluate`, `be-clean-corpus`, `be-repair-corpus`, `be-langid`, `be-similarity`, `be-word-align` | Short aliases |
| `bhaashik-` | `bhaashik-embeddings`, `bhaashik-repair-corpus`, `bhaashik-langid`, `bhaashik-similarity`, `bhaashik-word-align` | BhaashikKit namespace names |
| `bilingual-embeddings` | `bilingual-embeddings` | Legacy long-form |

The align/evaluate/clean-corpus commands are implemented and tested.

### BhaashikKit registry

The registry entry exists at
`../BhaashikKit/registries/projects/examples/bilingual-embeddings.toml`.

---

## Goals

1. Make `bhaashik.embeddings` the documented public import surface for
   BhaashikKit ecosystem usage.
2. Preserve `biembed` as the primary interface for researchers and developers
   working on or extending this project.
3. Preserve `bilingual_embeddings` as the implementation and compatibility path.
4. Rationalize the CLI naming: `biembed`/`biembed-*` is the first-class
   researcher CLI; `bhaashik-*` are the BhaashikKit ecosystem names.
5. Register this project with BhaashikKit.
6. Maintain the three CLI commands (`align`, `evaluate`, `clean-corpus`) whose
   backends already exist.
7. Add import smoke tests covering all three public surfaces.
8. Align config/data/resource conventions (already substantially done).
9. Avoid duplicating BhaashikKit registries, environment orchestration, or
   adapter CLIs.

### CLI-first development stance

This project is under active research and development. Binary executables are
built and tested during development but are not the primary workflow. The
primary interface for researchers and developers is:

1. **Python scripts in `scripts/`** with full argparse help and examples,
   called directly (`python scripts/train_bilingual_embeddings.py --help`).
2. **Installed CLI commands** (`biembed`, `biembed-*`) that delegate to those
   scripts or to library entry points — providing the same option surface as
   the scripts.
3. **Library imports** (`from biembed import ...`) for programmatic use and
   notebook work.

"Mature user-facing binary" packaging is a Phase 7+ concern; the refactor does
not accelerate it.

---

## Phase 0: Freeze Boundaries Before Editing

Deliverables:

- Create `../BhaashikKit/registries/projects/examples/bilingual-embeddings.toml`
  following the schema used by `align.toml` and `lrl-trans.toml`:

```toml
schema_version = "0.1"
project_id = "bilingual-embeddings"
display_name = "Bhaashik Bilingual Embeddings"
description = "Bilingual word embeddings, cross-lingual alignment, corpus repair, and dictionary induction for low-resource Indic language pairs."
maturity = "active"
notebooks = true
tags = ["embeddings", "word-alignment", "corpus-repair", "low-resource", "bilingual"]

[repository]
name = "BilingualEmbeddings"
path = "../BilingualEmbeddings"
url = "https://github.com/bhaashik/BilingualEmbeddings"

[package]
distribution_name = "bilingual-embeddings"
import_name = "bhaashik.embeddings"

[commands]
native = [
  "biembed",
  "biembed-train",
  "biembed-repair-corpus",
  "biembed-langid",
  "biembed-similarity",
  "biembed-word-align",
  "biembed-align",
  "biembed-evaluate",
  "biembed-clean-corpus",
  "bhaashik-embeddings",
  "bhaashik-repair-corpus",
  "bhaashik-langid",
  "bhaashik-similarity",
  "bhaashik-word-align",
]
adapter = "bk-biembed"

[aliases]
distribution_names = ["biembed"]
import_names = ["biembed", "bilingual_embeddings", "bi_embed"]
native_commands = [
  "be-train", "be-align", "be-evaluate", "be-clean-corpus",
  "be-repair-corpus", "be-langid", "be-similarity", "be-word-align",
  "bilingual-embeddings",
]

[python]
supported_versions = ["3.10"]

[data_packages]
required = []
optional = ["nllb-bho-hi", "nllb-hi-mag", "nllb-hi-mai"]

[layout]
config_paths = ["config.example.yaml"]
resource_paths = ["models"]
notebook_paths = ["notebooks"]
example_paths = ["examples", "scripts"]
managed_data_paths = ["input", "output", "corpus"]

[ui]
desktop = false
web = false

[[profiles]]
profile_id = "dev-conda"
backend = "conda"
python = "3.10"
optional = false
```

- Record compatibility policy in docs (CLAUDE.md already has an "Architecture
  Overview / Package Aliases" section; add a one-liner that names
  `bhaashik.embeddings` as the BhaashikKit ecosystem surface):
  - BhaashikKit ecosystem import: `bhaashik.embeddings`
  - Researcher/developer import: `biembed` (preferred for new code)
  - Implementation/compat import: `bilingual_embeddings`
  - Legacy alias: `bi_embed`

Verification:

```bash
python -c "import bhaashik.embeddings, biembed, bilingual_embeddings; print('ok')"
```

---

## Phase 1: Import and Package Surface Audit

Tasks:

- Search the repository for imports that should be using a public surface:

```bash
# In tests — these are fine to use bilingual_embeddings directly, but
# should also test through bhaashik.embeddings and biembed
grep -rn "from bilingual_embeddings\|import bilingual_embeddings" tests/

# In examples — should prefer biembed (already the case)
grep -rn "from bilingual_embeddings\|import bilingual_embeddings" examples/

# In notebooks — should use biembed
grep -rn "bilingual_embeddings" notebooks/
```

- Classify hits:
  - `tests/` using `bilingual_embeddings.*` directly — acceptable for
    internals tests, but add a separate smoke-test module for public surfaces.
  - `examples/` — already use `biembed.*`; no changes needed.
  - `notebooks/` numbered notebooks — already updated to `biembed` in v2.8.

- Add `tests/test_namespace_smoke.py` that verifies:
  - `bhaashik.embeddings.Config` and `bhaashik.embeddings.EmbeddingPipeline`
    are importable
  - `biembed.Config` and `biembed.EmbeddingPipeline` are importable
  - `bilingual_embeddings.Config` and `bilingual_embeddings.EmbeddingPipeline`
    are importable
  - All CLI entry-point functions import cleanly:
    - `bilingual_embeddings.cli.main`
    - `bilingual_embeddings.cli.train_command`
    - `bilingual_embeddings.corpus_repair_cli.repair_corpus_command`
    - `bilingual_embeddings.langid_cli.langid_command`
    - `bilingual_embeddings.similarity_cli.similarity_command`
    - `bilingual_embeddings.word_align_cli.word_align_command`

Verification:

```bash
pytest tests/test_namespace_smoke.py -v
```

---

## Phase 2: Make `bhaashik.embeddings` a Lazy Public Surface

Currently `bhaashik/embeddings/__init__.py` uses eager imports from
`bilingual_embeddings`, which pulls in heavy transitive dependencies at import
time.

Option A (recommended for now): keep implementation in `bilingual_embeddings`;
make `bhaashik.embeddings` a lazy shim, matching the pattern in
`biembed/__init__.py`.

Option B (later): physically move implementation to `bhaashik/embeddings/`;
provide reverse shim at `bilingual_embeddings`. Higher risk (package data,
notebook generation, scripts all need updating). Defer until after Option A is
stable.

### Option A implementation

Rewrite `bhaashik/embeddings/__init__.py` to:

```python
"""BhaashikKit public namespace for the bilingual embeddings framework.

Preferred import for BhaashikKit ecosystem code:
    from bhaashik.embeddings import Config, EmbeddingPipeline

Researcher/developer import (equivalent, shorter):
    from biembed import Config, EmbeddingPipeline

Implementation (compatibility):
    from bilingual_embeddings import Config, EmbeddingPipeline
"""
from __future__ import annotations
from pathlib import Path
from bilingual_embeddings import __author__, __version__

__all__ = ["Config", "EmbeddingPipeline", "__author__", "__version__"]

_LEGACY_PACKAGE_DIR = Path(__file__).resolve().parents[2] / "bilingual_embeddings"
__path__ = [str(_LEGACY_PACKAGE_DIR)]

def __getattr__(name: str):
    if name in ("Config", "EmbeddingPipeline"):
        from bilingual_embeddings.core.config import Config as _Config
        from bilingual_embeddings.core.pipeline import EmbeddingPipeline as _Pipeline
        g = globals()
        g["Config"] = _Config
        g["EmbeddingPipeline"] = _Pipeline
        return g[name]
    raise AttributeError(f"module 'bhaashik.embeddings' has no attribute {name!r}")
```

Exit criteria for Option A:

- `bhaashik.embeddings.Config` and `bhaashik.embeddings.EmbeddingPipeline`
  work for user-facing imports.
- `biembed.*` and `bilingual_embeddings.*` remain fully functional.
- `import bhaashik.embeddings` does not trigger torch/transformers loading.
- Smoke tests pass.

---

## Phase 3: Documentation Normalization

Tasks:

- Update `README.md` quickstart to show three import paths with clear labels:
  ```python
  # BhaashikKit ecosystem
  from bhaashik.embeddings import Config, EmbeddingPipeline
  # Researcher/developer (shorter, preferred for scripts and notebooks)
  from biembed import Config, EmbeddingPipeline
  # Direct implementation (backward compatible)
  from bilingual_embeddings import Config, EmbeddingPipeline
  ```

- Update `QUICKSTART.md` and `INSTALLATION.md` to mention `biembed` as the
  preferred developer import; add a note that `bhaashik.embeddings` is the
  BhaashikKit ecosystem path.

- `CLAUDE.md` "Package Aliases" section: add `bhaashik.embeddings` as the
  fourth alias with a "BhaashikKit public surface" label.

- Notebook templates (`notebooks/word_alignment/_generate_notebooks.py`):
  update any cells that still import from `bilingual_embeddings` at the top
  level to use `biembed` instead.

Verification:

```bash
# No bare bilingual_embeddings imports at the top level in notebooks
grep -rn "^from bilingual_embeddings\|^import bilingual_embeddings" \
  notebooks/word_alignment/learning/ \
  notebooks/word_alignment/development/ \
  notebooks/word_alignment/research/
# Expected: zero hits (internal cell imports are acceptable)
```

---

## Phase 4: Config, Data, and Resource Boundaries

Current state: already substantially aligned.

- `BASE_DIR` / `BHAASHIK_LOWRES_DATA_ROOT` — in use; documented in `CLAUDE.md`.
- `HF_HOME` / `TRANSFORMERS_CACHE` point into `$BASE_DIR/cache/`.
- Project-local outputs under `models/`, `output/` inside the repo.
- External NLLB corpora sourced from `$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/`.

Remaining tasks:

- Audit `bilingual_embeddings/data/` for any YAML/JSON assets; if any exist,
  register them in `pyproject.toml [tool.setuptools.package-data]` and access
  them via `importlib.resources` rather than path-relative `__file__` tricks.
- Add a test that verifies config/resource discovery works when the package is
  installed from a wheel (not editable) — i.e., `importlib.resources` finds
  the bundled assets.

Verification:

```bash
pytest tests/test_config.py -v -m "not requires_model"
```

---

## Phase 5: CLI Rationalization and Stub Implementation

### 5a. Naming rationalization

The three CLI families serve distinct audiences:

| Family | Audience | Status |
|---|---|---|
| `biembed` / `biembed-*` | Researchers and developers | **Primary** — keep, maintain full `--help` with examples |
| `bhaashik-*` | BhaashikKit ecosystem users | **Secondary** — keep as BhaashikKit-aligned names |
| `be-*` | Short aliases (convenience) | Keep but do not expand; document as aliases only |
| `bilingual-embeddings` / `bhaashik-embeddings` | Legacy | Keep for backward compat; not documented as primary |

No commands should be removed (installed wheels can be in the field); just
do not add more `be-*` aliases going forward.

### 5b. Implement the three CLI commands

Each CLI module has a backend:

| Command | Backend | Module |
|---|---|---|
| `biembed-align` / `biembed align` | `OrthogonalMapper`, `LinearMapper` | `bilingual_embeddings/alignment/mapping.py` |
| `biembed-evaluate` / `biembed evaluate` | `DictionaryEvaluator` | `bilingual_embeddings/dictionary/evaluator.py` |
| `biembed-clean-corpus` / `biembed clean-corpus` | `IndicLangDetector`, `LanguageIdentifier` | `bilingual_embeddings/langid/cleaners.py` |

Each command is implemented as a proper module (`alignment_cli.py`,
`evaluate_cli.py`, `clean_corpus_cli.py`) with:

- `argparse.ArgumentParser` with `description`, `epilog`, and all options.
- An `Examples:` section in the `--help` epilog showing real usage.
- The entry-point function registered in `pyproject.toml [project.scripts]`.
- The `biembed <subcommand>` dispatcher delegates to it.

CLI design rule (applies to all commands, new and existing): the `--help`
output alone should be enough for a researcher to run the command on a new
dataset without reading the docs.

### 5c. Verify existing CLIs

```bash
biembed --help
biembed-repair-corpus --help
biembed-langid --help
biembed-similarity --help
biembed-word-align --help
biembed-train --help
```

Each should exit 0 and produce non-trivial help with options and examples.

Verification:

```bash
# All console-script targets import cleanly
python -c "
from bilingual_embeddings.cli import (
    main, train_command, align_command, evaluate_command, clean_corpus_command
)
from bilingual_embeddings.corpus_repair_cli import repair_corpus_command
from bilingual_embeddings.langid_cli import langid_command
from bilingual_embeddings.similarity_cli import similarity_command
from bilingual_embeddings.word_align_cli import word_align_command
print('cli imports ok')
"
pytest tests/test_cli.py -v -m "not requires_model and not slow"
```

---

## Phase 6: Training and Research Workflow Preservation

This project is explicitly a research project; the `scripts/` directory is a
first-class interface alongside the CLIs.

Tasks:

- Ensure every script in `scripts/` has a `main()` function and a clean
  `argparse` setup callable via `python scripts/<name>.py --help`.
- Keep training modules importable under both `biembed.training` (via path
  redirect) and `bilingual_embeddings.core.pipeline` / alignment modules.
- Add import-only tests for core training surfaces that do not download models:
  - `AlignmentTrainer`, `AlignmentTrainerConfig` (from
    `bilingual_embeddings.alignment.alignment_trainer`)
  - `TransformerWordAligner`, `AlignmentLayer` (from
    `bilingual_embeddings.alignment.dedicated_layer`)
  - `AdversarialAligner` (guarded by `ADVERSARIAL_AVAILABLE`)
- Keep all heavyweight model/download tests marked `requires_model` or `slow`.

Verification:

```bash
pytest tests/test_alignment.py -v -m "not requires_model and not requires_gpu"
```

---

## Phase 7: Release and Tagging Policy

Minor compatibility release (Option A complete, current status: done):

- `bhaashik.embeddings` lazy + tested.
- Registry entry created in BhaashikKit.
- All three align/evaluate/clean-corpus CLIs implemented.
- Smoke tests pass.
- Version bumped to `3.0.0`; tag `v3.0` when publishing.

Major refactor release (Option B, physical move — future):

- Physically move implementation tree to `bhaashik/embeddings/`.
- Reverse shim at `bilingual_embeddings/` for compatibility.
- All console scripts work from installed wheel.
- Tag with a minor version that clearly signals the namespace change (e.g. `3.0`).

Release checklist:

```bash
pytest -m "not slow and not requires_model and not requires_gpu" -q
python -m build
pip install --force-reinstall dist/*.whl
python -c "
import bhaashik.embeddings, biembed, bilingual_embeddings
print('all import paths ok')
"
biembed --help
biembed-repair-corpus --help
```

---

## Phase 8: BhaashikKit Integration Handshake

Tasks that belong in BhaashikKit, not here:

- `bk-biembed` adapter CLI.
- Registry schema changes.
- Environment profile management (`profiles/` in BhaashikKit).
- Shared data package materialization.

Tasks this project must support (for BhaashikKit to consume):

- Stable native CLIs with parseable `--help` output.
- Clean imports with no side effects on `import bhaashik.embeddings`.
- `BASE_DIR` / `BHAASHIK_LOWRES_DATA_ROOT` conventions documented and honored.
- `pyproject.toml` metadata complete and accurate.
- `COMPATIBILITY_MATRIX.md` kept up to date.

---

## Execution Order and Priority

| Phase | Priority | Effort | Prerequisite |
|---|---|---|---|
| 0 — Registry entry | High | 30 min | None |
| 1 — Import audit + smoke test | High | 1–2 h | None |
| 2 — Lazy `bhaashik.embeddings` | High | 30 min | Phase 1 |
| 3 — Doc normalization | Medium | 1 h | Phase 2 |
| 5b — Implement 3 CLI commands | Completed | Done | None |
| 5c — Verify existing CLIs | Medium | 30 min | None |
| 4 — Config/resource audit | Low | 1 h | None |
| 6 — Training workflow tests | Low | 1 h | None |
| 7 — Tag v3.0 | Low | 15 min | Phases 0–5 |
| 8 — BhaashikKit handshake | Deferred | — | Phase 7 |

---

## Final Definition of Done

The refactor is complete when:

- `bhaashik.embeddings` is documented and tested as the BhaashikKit ecosystem
  import path.
- `biembed` remains the documented and tested primary import path for
  researchers and developers.
- `bilingual_embeddings` remains fully functional as the implementation and
  compatibility path.
- The three CLIs (`align`, `evaluate`, `clean-corpus`) are implemented
  with proper `--help` output and examples.
- All existing CLIs show non-trivial `--help` output with option tables and
  usage examples.
- Import smoke tests pass for all three public surfaces.
- Unit tests pass without network or GPU requirements.
- A registry entry exists in BhaashikKit for this project.
- `COMPATIBILITY_MATRIX.md` reflects the current tested combinations.
