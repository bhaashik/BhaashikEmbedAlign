# BilingualEmbeddings — Project Plan

## Purpose

BilingualEmbeddings provides a self-contained toolkit for building bilingual NLP resources for less-resourced Indic language pairs — primarily Bhojpuri, Magahi, and Maithili paired with Hindi — where no adequate pre-trained resources exist. The framework covers the full pipeline from noisy raw parallel data to usable bilingual embeddings, word alignments, and bilingual dictionaries. It is designed for integration with the Bhaashik annotation platform.

The central problem: standard NLP tools assume well-resourced languages. They cannot distinguish closely related Devanagari languages, cannot repair the noisy parallel corpora that are the only available training data, and do not produce the bilingual embedding spaces required for cross-lingual transfer or WordNet construction.

---

## Goals

### Completed

| Version | Goal |
|---------|------|
| v0.5 | Skeleton: core pipeline (data loading → embedding → alignment → dictionary → visualization), config system, ABCs |
| v1.0 | Language identification: GlotLID, FastText, langid, Lingua backends; comparable corpus cleaning |
| v2.0 | Corpus repair: orientation detection, delimiter normalization, DP sentence alignment (1:N/N:1), bilingual similarity scoring; WX-notation conversion; Bhojpuri/Magahi/Maithili corpora repaired (19,082 pairs, 99.9% retention) |
| v2.1 | Corpus evaluation and quality analysis scripts; alignment break detection |
| v2.2 | Neural word alignment CLI (`biembed-word-align` via AwesomeAligner/mBERT); standalone CLIs for langid, similarity; Jupyter notebooks |
| v2.3 | Hardware profiles for GTX 1070 (Pascal) and Titan V; 15 word alignment notebooks across 3 difficulty levels × 5 settings |
| v2.4 | Bug fixes across corpus repair, DP aligner, bilingual scorer; comprehensive test suite |
| v2.5 | Automated test verification integrated into `setup_project.py --all` workflow |
| v2.6 | Unified external artifact storage under `BASE_DIR` / `BHAASHIK_LOWRES_DATA_ROOT`; CLI help updates |

### Pending

| Priority | Goal | Notes |
|----------|------|-------|
| High | Implement `biembed align` CLI | Stub in `cli.py`; backend (`OrthogonalMapper`, `LinearMapper`) already exists |
| High | Implement `biembed evaluate` CLI | Stub; `dictionary/evaluator.py` provides the evaluation logic |
| Medium | Implement `biembed clean-corpus` CLI | Stub; `langid/cleaners.py` provides the backend |
| Medium | Make `IndicLangDetector` a first-class `biembed-langid` backend | Currently only accessible via `--backend indic` in `langid_cli.py`; should be fully integrated with `langid/identifier.py` |
| Medium | Add ML-based Indic language classifier | Current rule-based approach (20-30 markers/language) works but a trained classifier would improve confidence estimates and support more languages |
| Medium | Extend Indic language support | Add grammatical markers for Chhattisgarhi, Awadhi, and other Bihari/Indic languages |
| Low | Docker support | Mentioned in `INSTALLATION.md` and `REPRODUCIBILITY_SUMMARY.md` as planned |
| Low | CI/CD pipeline | No automated CI currently; tests pass locally but no GitHub Actions |

---

## Architecture Summary

### Package Structure

Three importable names resolve to one implementation:

```
biembed/              ← canonical alias; re-exports from bilingual_embeddings,
                        redirects __path__ so submodules are shared
bi_embed/             ← additional alias (empty stub)
bilingual_embeddings/ ← actual implementation; all new code goes here
```

The `biembed` alias was introduced to give a short, memorable name while keeping the full `bilingual_embeddings` namespace importable for backwards compatibility.

### Two Separate Configuration Systems

These must not be confused or merged:

| System | Class | Format | Used by |
|--------|-------|--------|---------|
| YAML config | `Config` (`core/config.py`) | `.yaml` file, dot-notation access | `EmbeddingPipeline` |
| Dict config | `RepairConfig` (`corpus_repair/pipeline.py`) | `set(key, value)` calls | `CorpusRepairPipeline` |

### Two Separate Adversarial/Optional Feature Flags

```python
from bilingual_embeddings.alignment import ADVERSARIAL_AVAILABLE       # MUSE-style GAN alignment
from bilingual_embeddings.alignment import DEDICATED_ALIGNMENT_AVAILABLE  # Song et al. (2020) layer
```

Both are `False` when PyTorch is absent; the associated class names become `None`.

### CLI Entry Points

The CLI uses a dispatcher pattern. One top-level command (`biembed`) dispatches to subcommands; each subcommand is also directly accessible as `biembed-<name>` and `be-<name>`:

```
biembed repair-corpus   ←→  biembed-repair-corpus  ←→  be-repair-corpus
biembed langid          ←→  biembed-langid          ←→  be-langid
biembed similarity      ←→  biembed-similarity      ←→  be-similarity
biembed word-align      ←→  biembed-word-align      ←→  be-word-align
biembed train           ←→  biembed-train           ←→  be-train       [implemented]
biembed align           ←→  biembed-align           ←→  be-align       [stub]
biembed evaluate        ←→  biembed-evaluate        ←→  be-evaluate    [stub]
biembed clean-corpus    ←→  biembed-clean-corpus    ←→  be-clean-corpus [stub]
```

All entry points are declared in `pyproject.toml [project.scripts]`; implementations live in `bilingual_embeddings/*.py`.

### External Artifact Layout

```
$BASE_DIR/  (= $BHAASHIK_LOWRES_DATA_ROOT = ~/nlp_resources by default)
  models/fasttext/         lid.176.bin, cc.{lang}.300.bin
  models/biembed/          project's trained models (mirror of repo models/)
  cache/huggingface/       HF_HOME
  cache/transformers/      TRANSFORMERS_CACHE
  cache/glotlid/

(inside repo)
  models/bilingual/{pair}/ fasttext.{src}.bin, fasttext.hi.bin, procrustes.{src}-hi.npz
  output/                  repair outputs, evaluation reports
```

`BHAASHIK_LOWRES_DATA_ROOT` is shared with the sibling `NLPLowResLangDataCollection` project; when that project has already downloaded NLLB or other corpora, point this variable at its root to avoid re-downloading.

---

## Key Implementation Details

### Corpus Repair Pipeline

The repair pipeline (`corpus_repair/`) addresses five noise types common in less-resourced parallel corpora:

1. **Pair orientation** — source and target sides swapped, either file-level or line-by-line. Detected by `OrientationDetector`; corrected by `PairCorrector` with `fix_per_line_orientation=True` for mixed files.
2. **Script/encoding** — WX romanization mixed with Devanagari. Detected by pattern matching; converted via `indic-transliteration`.
3. **Delimiter variation** — blank-line vs. tab-delimited. Handled by `DelimiterDetector`.
4. **Length mismatches** — files with different line counts. `DPSentenceAligner` handles 1:N / N:1 using bilingual embedding similarity scores from `BilingualSentenceScorer`.
5. **Language confusion** — Hindi text in a Maithili file, etc. `IndicLangDetector` (rule-based, ~20-30 grammatical markers per language) detects and fixes these; standard langid tools cannot distinguish Devanagari Indic languages.

Directory mode auto-discovers file pairs by base ID across subdirectories (`10_bho.txt` ↔ `10_hin.txt`) using the alias table in `langid/indic_markers.py`.

### IndicLangDetector and Indic Marker System

`langid/indic_markers.py` centralizes:
- `LANGUAGE_MARKERS` — per-language lists of distinctive grammatical markers
- `LANG_ALIASES` — normalization map (`bho`/`bhojpuri` → `bho`, `hi`/`hin`/`hindi` → `hin`, etc.)
- `BinaryLangDetector`, `make_binary_detector()` — classify between exactly two languages
- `canonical_code()`, `all_aliases()` — alias resolution utilities

`langid/cleaners.py:IndicLangDetector` wraps this as a drop-in replacement for standard langid, returning `(lang_code, confidence)`.

### Neural Word Alignment

`AwesomeAligner` (`alignment/word_aligner.py`) uses cross-attention from layer 8 of `aneuraz/awesome-align-with-co` (fine-tuned mBERT). Input must be pre-tokenized (whitespace-split). No separate `awesome-align` package is needed.

- `inter` method: intersection of forward + backward argmax → higher precision, not all source words aligned
- `argmax` method: forward argmax only → every source word gets an alignment

Pascal (GTX 1070) constraint: `batch_size ≤ 8`. Never use `bfloat16` on Pascal.

### Bilingual Embedding Training

FastText word vectors (200-dim) trained on NLLB parallel data per language pair, then aligned with Procrustes (`OrthogonalMapper`). The resulting `procrustes.{src}-hi.npz` is the input to `BilingualSentenceScorer` for DP alignment scoring.

- hi and mai have Common Crawl pre-trained vectors (`cc.*.300.bin`)
- bho and mag have no pre-trained vectors — trained from NLLB (bho-hi: 356k, mag-hi: 328k pairs)

### Test Suite

`pyproject.toml [tool.pytest.ini_options]` is the single pytest config source (`pytest.ini` has been removed). Active markers: `slow`, `requires_model`, `requires_gpu`, `integration`, `unit`.

---

## Known Issues

No currently known blocking issues. Previously resolved:

| Issue | Resolution |
|-------|------------|
| FastText Python API segfaults in WSL2 | No longer running in WSL2 (native Linux) |
| Version constants not bumped past 2.1.0 | Bumped to 2.6.0 in `pyproject.toml` and `bilingual_embeddings/__init__.py` |
| pytest.ini overrides pyproject.toml markers | `pytest.ini` deleted; `pyproject.toml` is now sole pytest config |
| Main package imports trigger full dep chain | `bilingual_embeddings/__init__.py` and `biembed/__init__.py` now use `__getattr__`-based lazy imports |
