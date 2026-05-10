# Compatibility Matrix

Tracks which combinations of interdependent package versions are known to work.

| bilingual-embeddings | Python | torch  | transformers | Status | Notes |
|----------------------|--------|--------|--------------|--------|-------|
| 2.6.0 | 3.10 | ≥2.1.0 | ≥4.35.0 | OK | Titan V (CUDA 12.1), GTX 1070 (CUDA 11.8) |
| 2.7.0 | 3.10 | ≥2.1.0 | ≥4.35.0 | OK | Lazy imports, circular import fix |
| 3.0.0 | 3.10.20 | ≥2.1.0 | ≥4.35.0 | OK | BhaashikKit namespace, `biembed`/`bi_embed` aliases, implemented align/evaluate/clean-corpus CLIs; 201 passed, 24 skipped on 2026-04-30 |
| 5.1.0 | 3.10.20 | ≥2.1.0 | ≥4.35.0 | OK | BhaashikKit refactoring complete; all CLIs use `biembed-*` names; 405 passed, 24 skipped |
| 5.2.0 | 3.10.20 | ≥2.1.0 | ≥4.35.0 | OK | `biembed-merge-models`, `biembed-joint-train`; IndicBERTv2 profile; 405 passed, 24 skipped |

## Notes

- `requires_model` and `requires_gpu` test markers skip tests needing downloaded models or GPU.
- Pascal (GTX 1070, CC 6.1): use `torch.float16` only — no `bfloat16` support.
- GlotLID is supported through the upstream repo/Hugging Face `cis-lmu/glotlid` FastText model; it is not declared as a PyPI dependency.
- Volunteer to add entries when testing on a new platform or package combination.
