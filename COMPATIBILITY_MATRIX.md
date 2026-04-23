# Compatibility Matrix

Tracks which combinations of interdependent package versions are known to work.

| bilingual-embeddings | Python | torch  | transformers | Status | Notes |
|----------------------|--------|--------|--------------|--------|-------|
| 2.6.0 | 3.10 | ≥2.1.0 | ≥4.35.0 | OK | Titan V (CUDA 12.1), GTX 1070 (CUDA 11.8) |
| 2.7.0 | 3.10 | ≥2.1.0 | ≥4.35.0 | OK | Lazy imports, circular import fix |

## Notes

- `requires_model` and `requires_gpu` test markers skip tests needing downloaded models or GPU.
- Pascal (GTX 1070, CC 6.1): use `torch.float16` only — no `bfloat16` support.
- Volunteer to add entries when testing on a new platform or package combination.
