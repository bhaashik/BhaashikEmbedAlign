# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

BilingualEmbeddings builds custom bilingual word embeddings from parallel corpora for less-resourced language pairs. These embeddings are used for word alignment, bilingual dictionary induction, cross-lingual transfer, WordNet construction, and integration with tools like the Bhaashik annotation platform. The framework also includes corpus repair tools to clean noisy parallel data before embedding training.

## Build and Test Commands

```bash
# Install in development mode (use one of these)
conda env create -f environment.yml && conda activate BilingualEmbeddings
pip install -e ".[all]"  # All optional deps
pip install -e .         # Core only

# Run automated setup (downloads models, creates directories)
python setup_project.py --all
python setup_project.py --verify  # Verify installation

# Testing
pytest                                          # Run all tests
pytest tests/test_config.py -v                  # Run specific file
pytest tests/test_config.py::test_config_creation -v  # Run specific test
pytest -m "not slow"                            # Skip slow tests
pytest -m "not requires_model"                  # Skip tests needing model downloads
pytest -m "not requires_gpu"                    # Skip GPU-only tests

# Code quality (line-length = 100)
black bilingual_embeddings/   # Format
flake8 bilingual_embeddings/  # Lint
mypy bilingual_embeddings/    # Type check
```

## Architecture Overview

Version 2.1.0 (defined in `pyproject.toml`; note `__init__.py` still says 0.1.0). Python 3.8-3.12 supported; conda environment pins Python 3.10.

### Main Entry Points

```python
from bilingual_embeddings import Config, EmbeddingPipeline

config = Config('config.yaml')
pipeline = EmbeddingPipeline(config)
results = pipeline.run()
```

### Core Pipeline Flow (`bilingual_embeddings/core/pipeline.py`)

The central workflow trains bilingual embeddings from parallel data and produces aligned cross-lingual representations:

1. **Data Loading** → `load_data()` via loaders in `data/loaders.py` (parallel, comparable, or monolingual corpora)
2. **Embedding Training** → `train_embeddings()` via models in `models/` (Word2Vec, FastText, or Transformer)
3. **Cross-lingual Alignment** → `align_embeddings()` via aligners/mappers in `alignment/` (maps source and target embeddings into shared space)
4. **Dictionary Generation** → `generate_dictionary()` via `dictionary/generator.py` (bilingual lexicon induction with CSLS)
5. **Visualization** → `visualize()` via `visualization/` (t-SNE, UMAP, PCA of aligned embeddings)

The pipeline can also be run step-by-step for finer control over each stage.

### Abstract Base Classes (`core/base.py`)

All extension points are defined by three ABCs:

| Base Class | Required Methods | Purpose |
|------------|-----------------|---------|
| `BaseEmbedding` | `train()`, `get_vector()`, `get_similar_words()`, `save()`, `load()` | Embedding models |
| `BaseAligner` | `train()`, `align()`, `save()`, `load()` | Word alignment algorithms |
| `BaseMapper` | `learn_mapping()`, `map()`, `save()`, `load()` | Cross-lingual mapping (Procrustes, adversarial, etc.) |

To add a new model/aligner/mapper: inherit from the corresponding ABC, implement all required methods, register in the module's `__init__.py`.

### Key Modules

| Module | Purpose |
|--------|---------|
| `models/` | Word2Vec, FastText, Transformer embeddings (inherit `BaseEmbedding`) |
| `alignment/` | Statistical/Neural/Hybrid word aligners + Linear/Orthogonal/NonLinear cross-lingual mappers |
| `alignment/word_aligner.py` | `AwesomeAligner` — neural word alignment via fine-tuned mBERT (`aneuraz/awesome-align-with-co`); no separate `awesome-align` pip package needed |
| `alignment/adversarial/` | MUSE-style unsupervised alignment without bilingual dictionaries (requires PyTorch) |
| `dictionary/` | Bilingual dictionary induction (`generator.py`), evaluation metrics (`evaluator.py`), WordNet construction (`wordnet.py`) |
| `langid/` | Multi-backend language ID (GlotLID, FastText, langid, Lingua) + `training/` for custom FastText models |
| `corpus_repair/` | Clean noisy parallel corpora before embedding training (detector/matcher/corrector/DP aligner) |
| `interop/` | Java bridge (JPype) for Bhaashik integration; Django REST API generation |

### Conditional PyTorch Imports

`alignment/__init__.py` conditionally imports adversarial alignment classes. Check `ADVERSARIAL_AVAILABLE` flag before using `AdversarialAligner`, `ProcrustesRefiner`, `CSLSMatcher`, or `Discriminator` (they are `None` when PyTorch is unavailable).

## Two Configuration Systems

**1. `Config` (YAML-based)** — Used by the main `EmbeddingPipeline`:
```python
config = Config('config.yaml')
config.get('embedding.model_type')  # dot-notation access
```
See `config.example.yaml` for all options (languages, data, embedding, alignment, mapping, dictionary, visualization, java_interop, django_api).

**2. `RepairConfig` (dict-based)** — Used by `CorpusRepairPipeline`:
```python
from bilingual_embeddings.corpus_repair import RepairConfig, CorpusRepairPipeline
config = RepairConfig()
config.set('source_lang', 'en')
config.set('target_lang', 'hi')
```
These are separate systems; `RepairConfig` does not use YAML files.

## CLI Architecture

**Dispatcher pattern** with one top-level command and direct entry points:

```bash
bilingual-embeddings <subcommand>  # Top-level dispatcher
be-repair-corpus                   # Corpus repair
be-langid                          # Language identification per line
be-similarity                      # Bilingual sentence-pair similarity (LaBSE or FastText+Procrustes)
be-word-align                      # Neural word alignment (awesome-align / mBERT)
be-train / be-align / be-evaluate / be-clean-corpus  # Defined but NOT YET IMPLEMENTED (stubs)
```

All entry points defined in `pyproject.toml` `[project.scripts]`. Implementations:
- `bilingual_embeddings/cli.py` — dispatcher + stub functions
- `bilingual_embeddings/corpus_repair_cli.py` — corpus repair
- `bilingual_embeddings/langid_cli.py` — `be-langid`
- `bilingual_embeddings/similarity_cli.py` — `be-similarity`
- `bilingual_embeddings/word_align_cli.py` — `be-word-align`

### New CLI Tools (v2.1)

**`be-langid`** — identifies language of each line; backends: `langid` (default), `fasttext`, `lingua`, `glotlid`, `indic` (rule-based for Devanagari languages). Outputs TSV/JSON/plain; supports `--filter-lang` / `--keep-only` filtering.

```bash
be-langid --input corpus.txt --backend indic --src-lang mai --tgt-lang hin
be-langid --input corpus.txt --filter-lang hi --threshold 0.8 --keep-only
```

**`be-similarity`** — computes cosine similarity for parallel sentence pairs:
- `--model labse` (default): LaBSE via sentence-transformers, GPU-recommended
- `--model bilingual`: project's own FastText + Procrustes mapping (faster, no GPU)

```bash
be-similarity --src src.txt --tgt tgt.txt --model labse --device cuda --threshold 0.5 --stats
be-similarity --src src.txt --tgt tgt.txt --model bilingual \
  --src-emb models/bilingual/mai-hin/fasttext.mai.bin \
  --tgt-emb models/bilingual/mai-hin/fasttext.hi.bin \
  --mapping models/bilingual/mai-hin/procrustes.mai-hi.npz
```

**`be-word-align`** — neural word alignment via `AwesomeAligner` (mBERT cross-attention). Input must be **pre-tokenized** (whitespace-split). Outputs Pharaoh format (`0-0 1-2`) or TSV.

```bash
be-word-align --src src.txt --tgt tgt.txt --device cuda --method inter
be-word-align --src src.txt --tgt tgt.txt --format tsv --output alignments.tsv
```

`AwesomeAligner` (`alignment/word_aligner.py`) uses attention from layer 8 of mBERT by default. Methods: `inter` (intersection of fwd+bwd argmax, higher precision) or `argmax` (fwd only, every source word aligned). Inherits `BaseAligner`.

## Corpus Repair (Data Preparation)

Parallel corpora for less-resourced languages are often noisy (swapped pairs, wrong delimiters, misalignments, wrong-language lines). The repair pipeline cleans them before embedding training.

### CLI Usage (`be-repair-corpus`)

```bash
# Single file (langid ON by default)
be-repair-corpus -i corpus.txt -s en -t hi

# Directory (recursive, auto-discovers and pairs files by base ID)
be-repair-corpus -d ./corpora/ -s en -t hi

# Dry run (show plan without executing)
be-repair-corpus -d ./corpora/ -s en -t hi --dry-run -v

# Disable similarity, keep only langid filtering
be-repair-corpus -i corpus.txt -s en -t hi --no-similarity

# Use LASER similarity model on GPU
be-repair-corpus -i corpus.txt -s en -t hi -m laser --device cuda

# Merge multiple file pairs into single output
be-repair-corpus -d ./corpora/ -s bho -t hin --merge
```

### Directory Auto-Pairing

The CLI auto-discovers and pairs files across subdirectories by matching base IDs (e.g., `10_bho.txt` pairs with `10_hin.txt`). Patterns: `corpus.lang.txt`, `corpus_lang.txt`, `corpus-lang.txt`. Built-in language aliases for Indic languages (`bho`/`bhojpuri`, `hi`/`hin`/`hindi`, `mai`/`maithili`, `mag`/`magahi`, etc.).

### DP Sentence Alignment (New in 2.0)

Default alignment method (`alignment_method='dp'`) supports 1:N and N:1 alignments using bilingual embeddings for scoring:

```bash
# With pre-trained bilingual embeddings (recommended)
be-repair-corpus -d ./corpora/ -s bho -t hin \
  --alignment-method dp \
  --src-emb models/bilingual/bho-hin/fasttext.bho.bin \
  --tgt-emb models/bilingual/bho-hin/fasttext.hi.bin \
  --mapping-path models/bilingual/bho-hin/procrustes.bho-hi.npz \
  --no-similarity --merge -y

# With auto-downloaded FastText embeddings for bilingual scoring
be-repair-corpus -d ./corpora/ -s bho -t hin --download-embeddings

# Legacy line-by-line alignment
be-repair-corpus -i corpus.txt -s en -t hi --alignment-method line
```

### Training Bilingual Embeddings from NLLB Data

NLLB parallel data is used to train per-language-pair FastText word vectors and Procrustes
mappings. Canonical location for downloaded corpora is `$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/`
(managed by `NLPLowResLangDataCollection`); legacy fallback is `input/nllb-parallel/`.

```bash
# Download NLLB parallel data from OPUS
# URLs: https://object.pouta.csc.fi/OPUS-NLLB/v1/moses/{pair}.txt.zip
# Available: bho-hi (356k), hi-mag (328k), hi-mai (550k)

# Train all three language pairs
python scripts/train_bilingual_embeddings.py --all --dim 200 --epoch 5

# Train a single pair
python scripts/train_bilingual_embeddings.py --pair bho-hin
```

Models are saved to `models/bilingual/{pair}/` (inside this repo):
- `fasttext.{src}.bin` — source language FastText (200-dim)
- `fasttext.hi.bin` — target language FastText (200-dim)
- `procrustes.{src}-hi.npz` — Procrustes mapping matrix (OrthogonalMapper format)

**FastText availability:** hi and mai have Common Crawl vectors (fasttext.cc); bho and mag do
not — they are trained from NLLB data.

### IndicLangDetector (Rule-Based Indic Language Detection)

In `repair_all_corpora_with_langid.py`. Standard langid tools cannot distinguish closely related Devanagari languages (Hindi, Maithili, Magahi, Bhojpuri). `IndicLangDetector` uses ~20-30 distinctive grammatical markers per language. Same interface as standard langid: `(lang_code, confidence)`. Also handles WX-to-Devanagari conversion and per-line source/target swap detection.

See `CORPUS_REPAIR_GUIDE.md` for full documentation.

## Data Formats

- **Parallel corpus**: TSV (`source\ttarget`) or JSON
- **Alignments**: Pharaoh format (`0-0 1-1 2-2`)
- **Dictionary**: JSON (`{"word": ["translation1", "translation2"]}`)
- **Embeddings**: Binary, text, Pickle, HDF5

## External Artifact Storage

All downloaded/cached artifacts are stored under `$BASE_DIR` (defaults to `~/nlp_resources`):

```
$BASE_DIR/
  models/
    fasttext/          # FastText LID model (lid.176.bin) + CC word vectors (cc.{lang}.300.bin)
    bilingual_embeddings/  # this project's own trained models
  cache/
    huggingface/       # HuggingFace model downloads (HF_HOME)
    transformers/      # transformers cache (TRANSFORMERS_CACHE)
    glotlid/           # GlotLID cache
    bilingual_embeddings/
```

Project-local outputs (trained bilingual embeddings, Procrustes mappings, reports) live inside the repo under `models/` and `output/`.

**`BHAASHIK_LOWRES_DATA_ROOT`** (or `$BASE_DIR`) is the canonical root for corpora and pretrained resources managed by the `NLPLowResLangDataCollection` project. When that project has already downloaded NLLB or other corpora, point this env var at its root and consume those artifacts instead of re-downloading.

```bash
export BASE_DIR="$HOME/nlp_resources"
export BHAASHIK_LOWRES_DATA_ROOT="$BASE_DIR"    # same root as NLPLowResLangDataCollection
export HF_HOME="$BASE_DIR/cache/huggingface"
export TRANSFORMERS_CACHE="$BASE_DIR/cache/transformers"
```

All CLI tools auto-read `BASE_DIR` for default model paths. `setup_project.py` downloads into these locations.

## Optional Dependency Groups

Install specific features: `pip install -e ".[group]"` where group is one of: `transformers`, `word-align`, `langid`, `corpus-repair`, `nlp`, `visualization`, `data`, `java`, `django`, `dev`, `docs`, `jupyter`, `all`.

The `word-align` group installs `transformers`, `torch`, and `accelerate` (same as `transformers` minus sentencepiece/huggingface_hub).

## Environment

- Linux (Ubuntu) with Conda environment `BilingualEmbeddings` (Python 3.10)
- Project path: `/data/projects/Bhaashik/Bhaashik-Projects-Shortlist/BilingualEmbeddings`
- Conda channels order matters: pytorch, nvidia, conda-forge, defaults
- Additional pip packages: `fasttext` (0.9.3), `datasets` (4.5.0)

### Hardware Configurations

| Config | GPU | CC | VRAM | CUDA | AMP dtype | Environment file | Config file |
|--------|-----|----|------|------|-----------|-----------------|-------------|
| Main desktop | Titan V (Volta) | 7.0 | 12 GB HBM2 | 12.1 | float16 | `environment.yml` | `config.example.yaml` |
| Laptop | GTX 1070 (Pascal) | 6.1 | 8 GB GDDR5 | 11.8 | float16 | `environment-laptop-gtx1070.yml` | `config-laptop-gtx1070.yaml` |

**Pascal (GTX 1070) constraints:** no BF16 support, no Tensor Cores, `batch_size ≤ 8` for AwesomeAligner, `≤ 16` for LaBSE. Never use `bfloat16` on Pascal — use `torch.float16` exclusively.

### Word Alignment Notebooks

15 notebooks in `notebooks/word_alignment/` × 3 levels × 5 settings:

| Setting | Target |
|---------|--------|
| `colab_cpu` / `colab_gpu` | Google Colab (CPU / T4 GPU) |
| `desktop_cpu` / `desktop_gpu` | Desktop — Titan V |
| `desktop_gpu_gtx1070` | Laptop — GTX 1070 (Pascal) |

Regenerate all notebooks: `python notebooks/word_alignment/_generate_notebooks.py`
