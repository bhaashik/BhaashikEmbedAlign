# Changelog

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
