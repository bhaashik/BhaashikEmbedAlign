# Changelog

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
