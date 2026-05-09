# Changelog

## 5.1.0 - 2026-05-09

### Changed
- Completed BhaashikKit ecosystem alignment (Phases 0–6 of BILEMBED_REFACTORING_PLAN.md).
- Added BhaashikKit registry entry (`BhaashikKit/registries/projects/examples/bilingual-embeddings.toml`).
- Made `bhaashik.embeddings` a lazy public surface — bare import no longer loads torch/transformers.
- Normalized all import surfaces: `bhaashik.embeddings` (BhaashikKit ecosystem), `biembed` (preferred dev alias), `bilingual_embeddings` (implementation/compat), `bi_embed` (legacy).
- Updated README, QUICKSTART, INSTALLATION to show all import paths with labels.
- Regenerated 27 indic_lowres_alignment notebooks to use `biembed.*` imports instead of `bilingual_embeddings.*`.
- Fixed `biembed-align`, `biembed-evaluate`, and `biembed` dispatcher `--help` prog names.
- Fixed `evaluate_cross_dataset.py` and `evaluate_repair_steps.py`: deferred `sacrebleu` import so `--help` works without the optional dependency.

### Added
- `tests/test_namespace_smoke.py`: 35 tests covering all four import aliases, object identity, lazy-import isolation (subprocess), and all CLI entry points.
- `tests/test_training_workflow.py`: 26 tests covering `AlignmentTrainer`, `AlignmentTrainerConfig`, `TransformerWordAligner`, `AlignmentLayer`, `AdversarialAligner` via both `bilingual_embeddings` and `biembed` paths; parametrized `--help` check for all 9 scripts in `scripts/`.

### Verified
- `pytest -q`: all tests pass (61 new tests across two new modules).
- All 9 scripts in `scripts/` respond to `--help` cleanly.
- `import bhaashik.embeddings` loads 6 modules (previously 600+).

## 5.0.0 - 2026-05-04

### Added
- Added lexicon rescoring with `biembed-lexicon score`.
- Added lexicon precision/coverage/MRR evaluation, tokenization fertility/UNK evaluation, and Markdown/JSON report helpers.
- Added `biembed-evaluate --task lexicon`, `--task tokenization`, and `--task ablation-report`.
- Added deterministic anchor-vector training fallback with `biembed-anchors train-fasttext` and anchor JSONL export with `biembed-anchors export-loss-data`.
- Added config-file support to `scripts/train_bilingual_transformer.py` for Indic profiles, tokenizer mode, MLM/TLM objective selection, teacher distillation, anchor artifacts, lexical supervision, ablation labels, checkpointing, phase selection, and parallel-corpus training mode.

### Changed
- Updated CLI help coverage and workflow tests for the remaining extension-plan commands.
- Updated notebook and documentation workflow surfaces to include lexicon scoring, anchor loss-data export, tokenization/lexicon evaluation, and config-driven training.
- Updated docs and notebooks to prefer Python script/module CLIs over installed executables for future Bhaashik workflows.
- Updated package version to `5.0.0` for the completed repository-local extension release.

### Remaining
- Full external validation still requires representative corpora, gold alignments, and GPU model checkpoints outside this repository.
- IndicBERTv2 checkpoint IDs remain intentionally not hard-coded until the exact Hugging Face model IDs are verified.
- `BhaashiPyAlign` and GlotLID remain external/sibling dependencies and are not vendored into this repository.

### Verified
- `pytest -q`: 340 passed, 24 skipped.
- `python -m build`: built `bilingual_embeddings-5.0.0.tar.gz` and `bilingual_embeddings-5.0.0-py3-none-any.whl`.
- `python -m twine check dist/*`: passed.

## 4.2.0 - 2026-05-02

### Added
- Added checkpoint discovery and resume helpers for long-running training stages.
- Added explicit DAPT/pretraining and NMT resume support through Hugging Face `resume_from_checkpoint`.
- Added alignment-stage checkpoints that preserve NMT weights, alignment layer weights, optimizer, scheduler, scaler, epoch, batch, and global-step state.
- Added `--resume-from-checkpoint`, `--pretrain-save-steps`, `--nmt-save-steps`, `--align-save-steps`, `--align-save-every-n-epochs`, and `--save-total-limit` options to `scripts/train_bilingual_transformer.py`.

### Changed
- Updated Indic low-resource configs, docs, README examples, and notebooks to use checkpoint/resume options for long-running stages.
- Updated package version to `4.2.0` for the checkpointing release.

### Verified
- `pytest -q`: 330 passed, 24 skipped.

## 4.1.0 - 2026-05-01

### Added
- Added stage-by-stage Indic low-resource alignment notebooks under `notebooks/indic_lowres_alignment/stages`.
- Added use-case notebooks under `notebooks/indic_lowres_alignment/usecases` for minimal Bhojpuri-Hindi, stronger Maithili-Hindi, and evaluation-only workflows.
- Added runtime notebook variants for each stage and use case:
  - `desktop_gpu.ipynb` for local CUDA workstations using the existing `BilingualEmbeddings` Conda environment.
  - `colab_gpu.ipynb` for Google Colab or similar hosted GPU services with clone and editable-install setup cells.
  - `kaggle_gpu.ipynb` for Kaggle notebooks using `/kaggle/working` paths.
- Added a notebook generator and notebook index for reproducible regeneration and easier navigation.
- Added tests that validate the Indic notebook generator, generated notebook metadata, expected workflow commands, and coexistence with the existing word-alignment notebooks.
- Added executable smoke-demo notebooks that generate synthetic corpora, Pharaoh alignments, metrics JSON, and tracking records without requiring external corpora.
- Added lightweight notebook experiment tracking through JSONL by default, with optional MLflow and W&B backend hooks.

### Changed
- Updated project documentation to point users to the new stage and use-case notebook suite.
- Updated package version to `4.1.0` for the notebook and workflow release.

### Completed
- Covered setup, environment validation, external data layout, normalization, lexicon extraction, tokenizer adaptation, bilingual anchors, MLM/TLM pretraining with distillation options, lexical-supervised alignment fine-tuning, and alignment evaluation.
- Verified the new notebook suite alongside the existing notebook generator tests.
- Completed a hosted-service variant beyond Colab through the Kaggle GPU profile.
- Completed runnable smoke-output coverage for environments that do not yet have representative corpora or checkpoints attached.
- Completed experiment-tracking examples with local JSONL, MLflow, and W&B options.

### External Validation Pending
- Execute the full training notebooks against representative external corpora and checkpoints when those artifacts are attached to a GPU environment.
- Add another hosted-service profile only if a future service requires setup different from Colab or Kaggle.
- Replace the optional tracking hooks with a single required backend only if Bhaashik standardizes one later.

### Verified
- `pytest -q`: 325 passed, 24 skipped.
- `pytest -q tests/test_indic_alignment_notebooks.py tests/test_notebook_generator.py`: 112 passed, 24 skipped.

## 4.0.0 - 2026-05-01

### Added
- Added optional teacher distillation for continued MLM/TLM pretraining with hidden-state MSE, hidden-state cosine, and logits KL losses.
- Added lexical alignment supervision for dedicated alignment-layer fine-tuning from canonical lexicon TSV files.
- Added alignment evaluation metrics with Pharaoh parsing, sure/possible AER, precision, recall, and F1.
- Added `biembed-evaluate --task alignment` for JSON alignment reports.
- Added low-resource Indic pipeline documentation and example configs for minimal and strong setups.
- Added `indic-align` optional dependency extra for transformer-heavy Indic alignment workflows.

### Changed
- Extended `scripts/train_bilingual_transformer.py` with alignment lexical supervision flags.
- Updated pytest markers for optional model, PyTorch, Transformers, GlotLID, GPU, and sibling BhaashiPyAlign tests.
- Updated package version to `4.0.0` for the major low-resource Indic alignment extension.

### Verified
- `pytest -q`: 286 passed, 24 skipped.

## 3.1.0 - 2026-05-01

### Added
- Added ISO 639-3 Indic language profiles and normalization utilities.
- Added seed lexicon extraction, merge, filtering, and stats commands.
- Added bilingual anchor mapping and nearest-neighbor anchor mining.
- Added tokenizer candidate selection, tokenizer extension planning, and embedding transplant artifacts.
- Added MLM/TLM pretraining objectives and lexical-anchor loss integration for `mlm_tlm_lexical`.
- Added extension implementation plan and deterministic tests for the new non-model pipeline pieces.

### Changed
- Extended `biembed` and `be-*` CLI entry points with Indic normalization, lexicon, anchors, and tokenizer commands.
- Kept heavy model behavior lazy and optional while preserving existing DAPT defaults.

### Verified
- `pytest -q`: 265 passed, 24 skipped.

## 3.0.0 - 2026-04-30

### Added
- Added `biembed` as the preferred researcher/developer namespace and `bi_embed` as a secondary compatibility alias.
- Added `bhaashik.embeddings` as the BhaashikKit ecosystem public namespace.
- Added implemented CLIs for `biembed-align`, `biembed-evaluate`, and `biembed-clean-corpus`, plus `be-*` aliases.
- Added GlotLID-compatible loading through FastText and Hugging Face Hub for `cis-lmu/glotlid/model.bin`.
- Added namespace smoke coverage for `bhaashik.embeddings`, `biembed`, `bi_embed`, and `bilingual_embeddings`.

### Changed
- Kept `bilingual_embeddings` as the implementation and compatibility package.
- Updated console-script metadata so `biembed-*` commands are the primary project CLIs.
- Updated documentation and environment manifests to treat GlotLID as an upstream repo/Hugging Face model, not as a PyPI package.
- Updated `biembed-word-align` help to clarify that `bhaashik-align` belongs to the sibling `BhaashiPyAlign` project when installed.

### Verified
- `conda run -n BilingualEmbeddings pytest -q -rs`: 201 passed, 24 skipped.
- Installed editable package in the existing `BilingualEmbeddings` Conda environment.
- Verified installed `biembed`, `biembed-align`, `biembed-evaluate`, and `biembed-clean-corpus` help output.
