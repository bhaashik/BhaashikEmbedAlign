# Plan To Finish The BhaashikKit-Aligned Refactor

Date: 2026-04-18

This plan is scoped to BhaashikLowsResLangTrans. It assumes BhaashikKit remains the
ecosystem manager and this project remains the owner of translation, NER,
transliteration, training, evaluation, and project-native workflows.

Historical provenance lives in the archived audit
[ARCHIVE/BHAASHIKKIT_REFACTORING_AUDIT.md](ARCHIVE/BHAASHIKKIT_REFACTORING_AUDIT.md)
and the scratch logs under `scratch/claude-conv-logs/` plus
`scratch/BhaashikLowsResLangTrans/CONVERSATION_LOG.md`.

## Goals

1. Make `bhaashik.trans` the documented public import surface.
2. Preserve `bhaashik.lowres_lang_trans` as a tested compatibility path.
3. Keep native commands stable.
4. Remove stale `src.*` and bare `universal_translate.*` guidance from current docs.
5. Align config, data-root, notebook, and packaging behavior with BhaashikKit specs.
6. Avoid duplicating BhaashikKit registries, environment orchestration, or adapter CLIs.
7. Finish with tests that verify imports, CLIs, docs snippets, and package metadata.

## Phase 0: Freeze Boundaries Before Editing

Deliverables:

- Confirm `../BhaashikKit/registries/projects/examples/lrl-trans.toml` remains the
  canonical registry entry.
- Confirm `../BhaashikKit/profiles/projects/lrl-trans/` remains the canonical
  environment-profile location.
- Add this repository's project-local metadata only if BhaashikKit needs it for
  discovery; do not duplicate registry schemas.
- Record compatibility policy in docs:
  - public preferred import: `bhaashik.trans`
  - implementation/compat import: `bhaashik.lowres_lang_trans`
  - legacy docs only: `src.*`

Verification:

```bash
python -c "import bhaashik.trans, bhaashik.lowres_lang_trans; print('ok')"
python -m pytest tests/test_bhaashik_trans_namespace.py -q
```

## Phase 1: Import And Package Surface Audit

Tasks:

- Run a repository-wide search for:
  - `from src.`
  - `import src.`
  - `from universal_translate`
  - `import universal_translate`
  - `bhaashik.lowres_lang_trans.universal_translate.core.registry`
  - old distribution names
- Classify hits as runtime code, tests, generated notebooks, current docs, archive
  docs, or scratch.
- Fix runtime code first.
- Add a small import smoke test that covers:
  - `bhaashik.trans.cli`
  - `bhaashik.trans.universal_translate`
  - `bhaashik.trans.ner`
  - `bhaashik.trans.transliteration`
  - `bhaashik.trans.training`
  - native console-script targets by importing their `main` functions

Known candidate fix:

- `src/bhaashik/lowres_lang_trans/packaging/gui/translation_window.py` should
  import the provider registry from
  `bhaashik.trans.universal_translate.providers.registry`, unless a new
  compatibility module is added intentionally.

Verification:

```bash
python -m pytest tests/test_bhaashik_trans_namespace.py tests/unit/test_ner tests/unit/test_transliteration -q
python -m pytest tests/unit/test_providers tests/unit/test_batch_pipeline/test_translation_pairs.py -q
```

## Phase 2: Decide Physical Package Move Or Long Compatibility Shim

There are two viable approaches.

Option A: keep implementation under `bhaashik.lowres_lang_trans`.

- Lowest immediate risk.
- `bhaashik.trans` remains a shim with tests.
- Docs prefer `bhaashik.trans`.
- Internal imports can be migrated gradually.

Option B: move implementation under `bhaashik/trans`.

- Best long-term alignment with BhaashikKit.
- Higher risk because package data, resource lookup, import paths, PyInstaller hooks,
  notebook generation, and console scripts all need careful updates.
- Requires a reverse compatibility shim at `bhaashik.lowres_lang_trans`.

Recommended path: Option A for the next minor release, then Option B as a major
refactor tag after import/doc/test drift is resolved.

Exit criteria for Option A:

- `bhaashik.trans.*` works for user-facing imports.
- `bhaashik.lowres_lang_trans.*` remains fully functional.
- Documentation clearly labels `bhaashik.lowres_lang_trans` as compatibility.

Exit criteria for Option B:

- package data loads under `bhaashik.trans`;
- `importlib.resources` or equivalent replaces path assumptions where possible;
- all console scripts work from installed wheel;
- old imports raise no errors and preferably emit deprecation warnings only in
  interactive contexts.

## Phase 3: Documentation Normalization

Tasks:

- Update current docs and quickstarts to avoid new `src.*` examples.
- Keep archive docs unchanged or mark them explicitly historical.
- Convert current user examples to:

```python
from bhaashik.trans.ner import NERConfig, get_ner
from bhaashik.trans.transliteration import TransliterationConfig, get_transliterator
from bhaashik.trans.universal_translate.providers.registry import create_translator
```

- Update `docs/BHAASHIK_INTEGRATION.md` to avoid hardcoded sibling path examples as
  the primary integration story. Mention BhaashikKit registry/profile discovery as
  the preferred ecosystem path.
- Update `docs/MT_TRAINING_INTEGRATION.md` and `docs/MORPHOLOGY_MODULE.md` so code
  snippets use current package paths.
- Update notebook generation templates in
  `src/bhaashik/lowres_lang_trans/scripts/generate_notebooks.py`.

Verification:

```bash
rg -n "from src\\.|import src\\.|from universal_translate|import universal_translate" README.md docs src/bhaashik/lowres_lang_trans/scripts/generate_notebooks.py
```

Expected result: only archived/historical or explicitly compatibility-labeled hits.

## Phase 4: Config, Data, And Resource Boundaries

Tasks:

- Keep shared corpus/model inputs under `BHAASHIK_LOWRES_DATA_ROOT` or `BASE_DIR`.
- Keep generated translations, checkpoints, reports, and experiment outputs under
  project-local output paths unless promoted to BhaashikKit data packages.
- Avoid adding new shared-data roots.
- Prefer `importlib.resources` for packaged prompt/config/data assets where feasible.
- Add tests for prompt/config discovery through both import paths.

Verification:

```bash
python -m pytest tests/unit/test_utils tests/unit/test_batch_pipeline/test_supercache_builder.py -q
```

## Phase 5: CLI And GUI Stabilization

Tasks:

- Verify every `pyproject.toml` console-script target imports.
- Verify root script stubs delegate to package scripts.
- Fix GUI translation worker registry imports and request object construction.
- Keep `bhaashik-gui` project-owned, while any future single executable shell remains
  a BhaashikKit-owned integration surface.
- Do not add `bk-lrl-trans` here; that belongs to BhaashikKit.

Verification:

```bash
python -c "from bhaashik.lowres_lang_trans.cli.translate import main; from bhaashik.lowres_lang_trans.cli.batch import main; from bhaashik.lowres_lang_trans.cli.ner import main; from bhaashik.lowres_lang_trans.cli.transliterate import main; print('cli imports ok')"
python scripts/verify.py --help
python scripts/translate_cli.py --help
python scripts/batch_translate.py --help
```

## Phase 6: Training And Research Workflow Preservation

Tasks:

- Keep training modules importable under both `bhaashik.trans.training` and
  `bhaashik.lowres_lang_trans.training`.
- Audit generated notebooks for invalid module names such as `training.trainer` if no
  such module exists.
- Add import tests for core training surfaces that do not download models:
  - configs
  - model factory
  - data loaders
  - merging classes
  - ensemble classes
  - RL config/trainer classes
  - APE config/classes
- Keep heavyweight model/download tests marked or separated.

Verification:

```bash
python -m pytest tests/unit/test_rl tests/unit/test_morphology tests/unit/test_evaluation -q
```

## Phase 7: Release And Tagging Policy

Minor compatibility release:

- complete docs/import/runtime fixes that do not physically move the package;
- bump patch version;
- tag as the next patch tag.

Major refactor release:

- physically move implementation to `bhaashik.trans`, if chosen;
- provide reverse compatibility for `bhaashik.lowres_lang_trans`;
- run full unit suite and targeted CLI/import smoke tests;
- tag with a major/minor version that clearly signals the namespace change.

Release checklist:

```bash
python -m pytest -q
python -m build
python -m pip install --force-reinstall dist/*.whl
python -c "import bhaashik.trans, bhaashik.lowres_lang_trans; print('imports ok')"
```

## Phase 8: BhaashikKit Integration Handshake

Tasks that belong in BhaashikKit, not here:

- `bk-lrl-trans` adapter CLI.
- registry schema changes.
- project install/update/sync orchestration.
- shared data package materialization.
- unified desktop shell.
- Django host integration.

Tasks this project should support:

- stable native CLIs;
- package metadata;
- `--help` surfaces that remain parseable;
- clear config/resource paths;
- environment variables documented consistently;
- lightweight import checks for BhaashikKit `doctor` or status commands.

## Final Definition Of Done

The refactor is complete when:

- `bhaashik.trans` is documented and tested as the public import path;
- `bhaashik.lowres_lang_trans` remains working as compatibility;
- current docs no longer teach stale imports;
- native CLIs and root script stubs import and show help;
- unit tests pass without network-only requirements;
- heavyweight model/API/HPC tests are explicitly separated;
- BhaashikKit can consume registry/profile metadata without this project duplicating
  BhaashikKit responsibilities;
- release tag and changelog explain the namespace and compatibility contract.

## v11.0.0 Completion Notes

The compatibility-first refactor path was completed for the `v11.0.0` milestone:

- `bhaashik.trans` remains the documented public import surface.
- `bhaashik.lowres_lang_trans` remains the implementation and compatibility path.
- Runtime code no longer references the stale GUI provider-registry path.
- Current docs and notebook templates were normalized away from `src.*` and bare
  `universal_translate.*` examples.
- Public provider, merging, and ensemble imports were smoke-tested through
  `bhaashik.trans`.
- The physical package move to `src/bhaashik/trans` is intentionally deferred to a
  later, higher-risk migration after downstream scripts and notebooks are stable.

## Important Caveat

Go through the file BHAASHIKKIT_REFACTORING_PLAN.md, which outlines the way Bhaashik family projects are being refactored. Create a plan for applying this plan to this project. However, not with emphasis that we will still be having proper CLI scripts with all options and usage help, along with examples, for all the functionality of the project. The binary executables will be created, but we will not be using them most of the time, except for testing them, for now as the project is still under development and is a research project. That path -- of binary excutables -- is meant for a little later when the project has matured and stabilized and even then those deliverables will be for users who just want to use this project as it is, not for researchers and developer who may want to work further on it or extend/customize it for their purpose.