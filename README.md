# BilingualEmbeddings

[Lightning AI quickstart for all three repositories — CPU, GPU, checkpoint recovery and results import](scripts/lightning/README.md) from this branch. One toolkit runs all three projects. Start with CPU and import the private results JSON into the 16-check worksheet.

[Lightning AI checklist](docs/lightning-checklist.md) · [Interactive Lightning worksheet](docs/lightning-checklist-interactive.html)

D01 passed on all three reviewed branches. Review CPU proposals, traceability and exchange together with the matching sibling versions. Require G03 and representative workload measurements for GPU performance claims.

Download the raw HTML and open it locally. Start on CPU. Export the record before closing and keep it outside Git.

[Manual testing checklist](docs/manual-testing.md) · [Interactive worksheet](docs/manual-testing-interactive.html)

Test all three refactor branches on Lightning CPU first, then GPU. Download the raw HTML file and open it locally. Export the record before closing and keep it outside Git.

For Phase 5.6 R1, see the [handoff](HANDOFF.md) and the
[shared task menu](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/scripts/ui/README.md).
From this checkout with the MT repository alongside it, run
`python ../BhaashikMTFinetuning/scripts/ui/launch.py --list embed`.

## Project scope

See [sentence alignment for MT preparation](docs/SENTENCE_ALIGNMENT.md) for line and dynamic-programming proposals.

**BhaashikEmbedAlign builds and evaluates bilingual word representations.**
Use this repository to repair parallel corpora, identify languages, train
embeddings, map two embedding spaces into a shared space, induce bilingual
dictionaries and predict word links within sentence pairs. The main focus
is low-resource Indic language pairs such as Bhojpuri–Hindi, Maithili–Hindi
and Magahi–Hindi.

| If you need to… | Start here |
| --- | --- |
| Learn which words correspond across a corpus | Follow the [embedding quick start](docs/QUICKSTART.md) for training and dictionary induction. |
| Locate corresponding words in a particular sentence pair | Follow the [word alignment guide](docs/WORD_ALIGN_GUIDE.md). PyAlign also offers automatic word alignment. |
| Inspect and correct predictions by hand | Open explicit-NULL A3 in the [PyAlign reviewer](https://github.com/bhaashik/BhaashikPyAlign/blob/refactor/reconcile-pyalign/docs/REVIEW.md). |
| Adapt a translation model | Use [BhaashikMTFinetuning](https://github.com/bhaashik/BhaashikMTFinetuning) with parallel sentence pairs. Embeddings and word links are optional. |

**v5.2.0** — Part of the [BhaashikKit](https://github.com/bhaashik) ecosystem.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Features

- **Embedding models**: Word2Vec, FastText (subword), Transformer (mBERT, IndicBERTv2, MuRIL)
- **Three training workflows**: Song et al. (2020) cascade, merge-then-train, joint bilingual MLM
- **Cross-lingual mapping**: Linear, orthogonal (Procrustes), non-linear; adversarial MUSE-style (no seed dictionary required)
- **Neural word alignment**: AwesomeAligner via mBERT cross-attention (Pharaoh output)
- **Dictionary induction**: CSLS-based bilingual lexicon generation and evaluation
- **Corpus repair**: Detect and fix swapped pairs, wrong delimiters, misalignments, wrong-language lines, 1:N splits
- **Language identification**: GlotLID, FastText LID, langid, Lingua; rule-based Indic discriminator for closely related Devanagari languages
- **Low-resource Indic tools**: ISO 639-3 normalization profiles, seed lexicon builder, bilingual anchors, tokenizer extension candidates, MLM/TLM pretraining, lexical alignment supervision, teacher distillation, AER evaluation
- **Visualization**: t-SNE, UMAP, PCA of aligned embedding spaces
- **Java interop**: JPype bridge for Bhaashik annotation platform integration

---

## Import Paths

All four names resolve to the same implementation in `bilingual_embeddings/`:

| Import | Role |
|---|---|
| `bhaashik.embeddings` | BhaashikKit ecosystem canonical public path |
| `biembed` | Preferred alias for researchers and developers |
| `bilingual_embeddings` | Implementation / backward-compatibility path |
| `bi_embed` | Legacy alias — avoid in new code |

```python
from biembed import Config, EmbeddingPipeline   # preferred
```

Always add new code to `bilingual_embeddings/`; all aliases pick it up automatically via `__path__` redirect.

---

## Quick Start

### Install

```bash
# Conda environment (recommended — pins Python 3.10)
conda env create -f environment.yml && conda activate BilingualEmbeddings

# Or pip, editable mode
pip install -e .          # core only
pip install -e ".[all]"   # all optional dependencies
```

Optional dependency groups: `transformers`, `word-align`, `langid`, `corpus-repair`, `nlp`, `visualization`, `data`, `java`, `dev`, `jupyter`.

### Run the pipeline

```python
from biembed import Config, EmbeddingPipeline

config = Config('config.yaml')
pipeline = EmbeddingPipeline(config)
results = pipeline.run()

print(f"Dictionary size: {len(results['dictionary'])}")
```

Run individual stages:

```python
pipeline.load_data()
pipeline.train_embeddings()
pipeline.align_embeddings()
dictionary = pipeline.generate_dictionary('./output/dictionary.json')
pipeline.visualize('./output/embeddings.png')
```

See [config.example.yaml](config.example.yaml) for all configuration options.

---

## CLI Reference

The primary command is `biembed <subcommand>` (aliases: `bilingual-embeddings`, `bhaashik-embeddings`). Each tool also has a `be-*` legacy alias (e.g. `be-train`, `be-align`); these are equivalent and not repeated below.

### Training

| Command | Description |
|---|---|
| `biembed-train` | Song et al. (2020): DAPT → NMT → dedicated alignment layer cascade |
| `biembed-merge-models` | Merge two pretrained monolingual models into a bilingual initialization (new v5.2) |
| `biembed-joint-train` | Joint src MLM + tgt MLM + cross-lingual alignment in a single loop (new v5.2) |

### Data Preparation

| Command | Description |
|---|---|
| `biembed-indic-normalize` | Normalize Indic text using ISO 639-3 language profiles |
| `biembed-lexicon` | Build, score, and filter seed lexicons from parallel data |
| `biembed-tokenizer` | Generate tokenizer extension candidates for low-resource languages |
| `biembed-anchors` | Bilingual anchor mapping and mining |

### Alignment and Evaluation

| Command | Description |
|---|---|
| `biembed-align` | Learn linear or orthogonal (Procrustes) cross-lingual mapping from paired `.npy` matrices |
| `biembed-word-align` | Neural word alignment via AwesomeAligner / mBERT; outputs Pharaoh format |
| `biembed-evaluate` | Evaluate bilingual dictionaries, word alignments (AER), and tokenization |

### Corpus Tools

| Command | Description |
|---|---|
| `biembed-repair-corpus` | Detect and repair noisy parallel corpora (swaps, splits, joins, wrong-language lines) |
| `biembed-clean-corpus` | Filter mono or parallel corpora using language identification |
| `biembed-langid` | Identify language of each line; supports multiple backends and Indic rule-based detection |
| `biembed-similarity` | Compute bilingual sentence-pair cosine similarity (LaBSE or project FastText+Procrustes) |

---

## Training Workflows

### (a) Song et al. (2020) cascade: DAPT → NMT → alignment layer

The original three-phase training pipeline. Start from a pretrained multilingual model, adapt it to the domain, optionally fine-tune an NMT objective, then add a dedicated alignment layer.

```bash
# Run all three phases on a bho-hin pair
python scripts/train_bilingual_transformer.py \
    --config configs/indic_lowres_alignment.example.yaml \
    --phase all \
    --use-parallel-for-training \
    --device cuda

# Resume alignment phase from latest checkpoint with lexical supervision
python scripts/train_bilingual_transformer.py \
    --config configs/indic_lowres_alignment.example.yaml \
    --phase align \
    --alignment-lexicon "$BHAASHIK_LOWRES_DATA_ROOT/dictionaries/bho-hin/seed.tsv" \
    --alignment-lexical-loss-weight 0.1 \
    --align-save-steps 1000 \
    --resume-from-checkpoint latest \
    --device cuda
```

`biembed-train` (alias: `be-train`) is a thin wrapper around `scripts/train_bilingual_transformer.py`. Prefer the script directly for new workflows — it exposes every argument. Checkpoints are supported at every phase via `--pretrain-save-steps`, `--nmt-save-steps`, `--align-save-steps`, and `--resume-from-checkpoint latest`.

### (b) Merge-then-train: bilingual initialization from two monolingual models

Combine two independently trained monolingual models into a single bilingual model, then fine-tune with cross-lingual objectives. Useful when good monolingual checkpoints already exist.

```bash
# Step 1: merge two pretrained models into a bilingual initialization
biembed-merge-models \
    --src-model ai4bharat/IndicBERTv2-MLM-Sam-TLM \
    --tgt-model google/muril-base-cased \
    --output models/merged/bho-hin \
    --strategy src_base \
    --src-language Bhojpuri --tgt-language Hindi

# Step 2: fine-tune the merged model with alignment objectives
biembed-joint-train \
    --model models/merged/bho-hin \
    --parallel-src "$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.bho" \
    --parallel-tgt "$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.hin" \
    --src-lang bho --tgt-lang hin \
    --output models/joint/bho-hin
```

### (c) Joint training: src MLM + tgt MLM + cross-lingual alignment

A single training loop that jointly optimizes monolingual MLM for both languages plus a cross-lingual alignment loss (Zhang et al. style). No NMT decoder required. Alignment loss can be TLM (translation language modeling) or contrastive NT-Xent on CLS embeddings; an optional Pharaoh file adds word-level supervision.

```bash
biembed-joint-train \
    --model ai4bharat/IndicBERTv2-MLM-Sam-TLM \
    --src-corpus "$BHAASHIK_LOWRES_DATA_ROOT/corpora/monolingual/bho/train.txt" \
    --tgt-corpus "$BHAASHIK_LOWRES_DATA_ROOT/corpora/monolingual/hin/train.txt" \
    --parallel-src "$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.bho" \
    --parallel-tgt "$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.hin" \
    --src-lang bho --tgt-lang hin \
    --alignment-loss contrastive --word-align-weight 0.1 \
    --output models/joint/bho-hin \
    --device cuda
```

See [configs/joint_bilingual_alignment.example.yaml](configs/joint_bilingual_alignment.example.yaml) for all options.

---

## Low-Resource Indic Alignment

BilingualEmbeddings v5 provides an end-to-end alignment pipeline for low-resource Indic language pairs. ISO 639-3 codes are used throughout (`bho`, `mai`, `mag`, `awa`, `bra`, `mwr`, `npi`, bridge language `hin`); short aliases like `hi` are accepted at input boundaries only.

Supported NLLB language pairs (downloaded from OPUS): `bho-hin` (~356k), `hi-mag` (~328k), `hi-mai` (~550k).

**Minimal CPU-safe data preparation:**

```bash
# 1. Normalize
biembed-indic-normalize --language bho --input bho.raw.txt --output bho.norm.txt
biembed-indic-normalize --language hin --input hin.raw.txt --output hin.norm.txt

# 2. Build and score seed lexicon
biembed-lexicon extract \
    --source bho.norm.txt --target hin.norm.txt \
    --source-lang bho --target-lang hin \
    --output bho-hin.seed.tsv

biembed-lexicon score \
    --input bho-hin.seed.tsv --output bho-hin.scored.tsv --edit-weight 0.3

# 3. Tokenizer extension candidates
biembed-tokenizer select \
    --language bho --corpus bho.norm.txt \
    --existing-vocab base_vocab.txt \
    --lexicon bho-hin.scored.tsv \
    --output bho.added_tokens.jsonl
```

**Alignment evaluation:**

```bash
biembed-evaluate --task alignment \
    --predicted pred.align \
    --sure gold.sure.align --possible gold.possible.align \
    --output reports/bho-hin.alignment.json

biembed-evaluate --task lexicon \
    --predicted-lexicon bho-hin.mined.tsv --gold-lexicon bho-hin.gold.tsv \
    --output reports/bho-hin.lexicon.json
```

Full documentation: [docs/indic_lowres_alignment.md](docs/indic_lowres_alignment.md)
Config templates: [configs/indic_lowres_alignment.example.yaml](configs/indic_lowres_alignment.example.yaml), [configs/indic_lowres_alignment.indicbert.yaml](configs/indic_lowres_alignment.indicbert.yaml)

---

## Corpus Repair

Parallel corpora for low-resource languages are often noisy. The repair pipeline detects and fixes swapped sentence pairs, wrong delimiters, wrong-language lines, and misalignments using language identification and optional bilingual similarity scoring.

```bash
# Single file
biembed-repair-corpus -i corpus.txt -s bho -t hin

# Directory (auto-pairs files by base ID)
biembed-repair-corpus -d ./corpora/ -s bho -t hin --dry-run -v

# DP sentence alignment with pre-trained bilingual embeddings
biembed-repair-corpus -d ./corpora/ -s bho -t hin \
    --alignment-method dp \
    --src-emb models/bilingual/bho-hin/fasttext.bho.bin \
    --tgt-emb models/bilingual/bho-hin/fasttext.hi.bin \
    --mapping-path models/bilingual/bho-hin/procrustes.bho-hi.npz \
    --no-similarity --merge -y
```

See [CORPUS_REPAIR_GUIDE.md](docs/CORPUS_REPAIR_GUIDE.md) for complete documentation.

---

## Shared Data Management

Set `BHAASHIK_LOWRES_DATA_ROOT` (or `BASE_DIR`) to point at artifacts already downloaded by the `NLPLowResLangDataCollection` project. This avoids re-downloading corpora and pretrained models.

```bash
export BASE_DIR="$HOME/nlp_resources"
export BHAASHIK_LOWRES_DATA_ROOT="$BASE_DIR"
export HF_HOME="$BASE_DIR/cache/huggingface"
export TRANSFORMERS_CACHE="$BASE_DIR/cache/transformers"
```

All CLI tools read `BASE_DIR` for default model paths. Repo-local outputs (trained embeddings, mappings, reports) stay under this project's own `models/` and `output/` directories.

---

## Documentation

| Document | Description |
|---|---|
| [QUICKSTART.md](docs/QUICKSTART.md) | Quick start guide |
| [INSTALLATION.md](docs/INSTALLATION.md) | Detailed installation instructions |
| [SETUP_GUIDE.md](docs/SETUP_GUIDE.md) | Environment setup and project initialization |
| [CORPUS_REPAIR_GUIDE.md](docs/CORPUS_REPAIR_GUIDE.md) | Parallel corpus repair pipeline |
| [LANGID_GUIDE.md](docs/LANGID_GUIDE.md) | Language identification and corpus filtering |
| [LANGID_TRAINING_GUIDE.md](docs/LANGID_TRAINING_GUIDE.md) | Training custom FastText language ID models |
| [ADVERSARIAL_ALIGNMENT_GUIDE.md](docs/ADVERSARIAL_ALIGNMENT_GUIDE.md) | Unsupervised MUSE-style adversarial alignment |
| [docs/indic_lowres_alignment.md](docs/indic_lowres_alignment.md) | Low-resource Indic alignment end-to-end guide |
| [PROJECT_STRUCTURE.md](scratch/legacy_docs/PROJECT_STRUCTURE.md) | Historical repository layout and architecture |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution guidelines |
| [CHANGELOG.md](CHANGELOG.md) | Version history |
| [config.example.yaml](config.example.yaml) | Main pipeline configuration template |
| [configs/indic_lowres_alignment.example.yaml](configs/indic_lowres_alignment.example.yaml) | Indic alignment config (mBERT baseline) |
| [configs/indic_lowres_alignment.indicbert.yaml](configs/indic_lowres_alignment.indicbert.yaml) | Indic alignment config (IndicBERTv2 profile) |
| [configs/joint_bilingual_alignment.example.yaml](configs/joint_bilingual_alignment.example.yaml) | Joint bilingual training config |

---

## Development

```bash
# Install in development mode with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest                              # all tests
pytest tests/test_config.py -v     # specific file
pytest -m "not slow"               # skip slow tests

# Code quality (line-length = 100)
black biembed/ bilingual_embeddings/
flake8 biembed/ bilingual_embeddings/
mypy biembed/ bilingual_embeddings/
```

Pytest config is in `pyproject.toml` under `[tool.pytest.ini_options]`. Active markers: `slow`, `requires_model`, `requires_gpu`, `integration`, `unit`.

---

## Citation

If you use BilingualEmbeddings in your research, please cite:

```bibtex
@software{biembed,
  title     = {BilingualEmbeddings: A Framework for Low-Resource Bilingual Embeddings},
  author    = {Bhaashik Project},
  year      = {2026},
  url       = {https://github.com/bhaashik/BhaashikEmbedAlign}
}
```

---

## License

MIT License — see the [LICENSE](LICENSE) file for details.

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.
