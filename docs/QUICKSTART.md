# BilingualEmbeddings — Quick Start

> **Project scope** — [BhaashikEmbedAlign](../README.md#project-scope) learns bilingual embeddings and lexical correspondences from parallel corpora.
> For links between tokens in individual sentence pairs, see [word alignment](WORD_ALIGN_GUIDE.md).

## 1. Installation

Choose the method that matches your hardware and workflow.

---

### Option A: Conda (recommended for GPU research)

**Desktop — Titan V (CUDA 12.1, CC 7.0)**
```bash
git clone --branch refactor/corpus-alignment --single-branch https://github.com/bhaashik/BhaashikEmbedAlign.git BilingualEmbeddings
cd BilingualEmbeddings
conda env create -f environment.yml          # ⏱ ~5–15 min
conda activate BilingualEmbeddings
```

**Laptop — GTX 1070 (CUDA 11.8, Pascal, 8 GB VRAM, i7, 32 GB RAM)**
```bash
git clone --branch refactor/corpus-alignment --single-branch https://github.com/bhaashik/BhaashikEmbedAlign.git BilingualEmbeddings
cd BilingualEmbeddings
conda env create -f environment-laptop-gtx1070.yml   # ⏱ ~12–25 min
conda activate BilingualEmbeddings
```

**HPC cluster (NFS filesystem — submit as an interactive job, not the login node)**
```bash
# Load your site's conda module first, e.g.:
module load miniconda3      # site-specific; name varies
git clone --branch refactor/corpus-alignment --single-branch https://github.com/bhaashik/BhaashikEmbedAlign.git BilingualEmbeddings
cd BilingualEmbeddings
conda env create -f environment.yml          # ⏱ ~15–30 min (NFS is slow for many small files)
conda activate BilingualEmbeddings
```

Both conda environments install the package in editable mode (`-e .`) automatically — no separate `pip install` step needed.

---

### Option B: pip + pyproject.toml (any platform, including Colab)

```bash
git clone --branch refactor/corpus-alignment --single-branch https://github.com/bhaashik/BhaashikEmbedAlign.git BilingualEmbeddings
cd BilingualEmbeddings

# Core only
pip install -e .

# With transformer training support (DAPT, NMT, alignment layer)
# ⏱ Titan V / HPC: 3–8 min | GTX 1070 laptop: 6–15 min | Colab T4: 4–8 min
pip install -e ".[transformers]"

# With all features
pip install -e ".[all]"

# Mix and match — see pyproject.toml [project.optional-dependencies] for groups:
pip install -e ".[transformers,langid,corpus-repair,word-align,jupyter]"
```

Available extras defined in `pyproject.toml`:

| Extra | What it adds |
|-------|-------------|
| `transformers` | HuggingFace transformers, PyTorch, accelerate, datasets, sentencepiece |
| `word-align` | Same as transformers (for `be-word-align` / AwesomeAligner) |
| `langid` | GlotLID, FastText LID, Lingua |
| `corpus-repair` | sentence-transformers (LaBSE), LASER |
| `visualization` | UMAP, seaborn |
| `nlp` | NLTK, spaCy |
| `data` | pandas, h5py |
| `java` | JPype1 (Bhaashik Java bridge) |
| `django` | Django, DRF (REST API generation) |
| `jupyter` | Jupyter, notebook, ipywidgets |
| `dev` | pytest, black, flake8, mypy, coverage |
| `all` | Everything above |

---

### Option C: Google Colab (T4 GPU)

Paste into the first notebook cell — must re-run each session since Colab resets on disconnect:

```python
# ⏱ ~4–8 min  (Google datacenter network; re-run after each session reset)
!git clone --branch refactor/corpus-alignment --single-branch https://github.com/bhaashik/BhaashikEmbedAlign.git BilingualEmbeddings
%cd BilingualEmbeddings
!pip install -e ".[transformers,langid,corpus-repair]" -q
!python setup_project.py --all
```

> **Colab GPU note**: the T4 runtime already has PyTorch and CUDA; pip only installs the HuggingFace stack on top.  Use `batch_size ≤ 32` for LaBSE/MuRIL, `batch_size ≤ 16` for AwesomeAligner.

---

## 2. Automated Setup (models + directories + tests)

After installing the package, run this once to download small models, create the
project directory layout, and verify the installation with a smoke test:

```bash
# ⏱ All hardware: 1–6 min  (~10 MB total: FastText LID model + NLTK data)
# Smoke tests run automatically at the end — expect "146 passed, ~27 skipped, 0 failed"
python setup_project.py --all

# Or selectively:
python setup_project.py --models    # FastText LID model (~900 KB)
python setup_project.py --nltk      # NLTK punkt, stopwords, wordnet
python setup_project.py --data      # Create data/ output/ models/ logs/ dirs

# Verify everything installed correctly:
python setup_project.py --verify
```

### Testing the installation

`--all` already runs a smoke suite.  To dig deeper:

```bash
# Smoke tests only (fast, no model downloads or GPU needed, ~10–30 s)
python setup_project.py --test

# Full suite — skips expected for optional libraries you haven't installed
python setup_project.py --test-full

# Full suite with coverage (standard development run)
pytest
```

After `--test`, the script prints a skip summary with the `pip install` command
needed to activate each skipped feature group.  See
[Running Tests After Installation](INSTALLATION.md#running-tests-after-installation)
for a full explanation of test markers and progressive installation.

---

## 3. Downloading Required Data and Models

### NLLB Parallel Data (for bilingual transformer training)

The `biembed-train` pipeline uses NLLB parallel data from OPUS.
Download the language pairs you need:

```bash
mkdir -p input/nllb-parallel
cd input/nllb-parallel

# Bhojpuri–Hindi (~356 K pairs, ~17 MB zip)
wget "https://object.pouta.csc.fi/OPUS-NLLB/v1/moses/bho-hi.txt.zip"
unzip bho-hi.txt.zip -d bho-hi/

# Magahi–Hindi (~328 K pairs, ~16 MB zip)
wget "https://object.pouta.csc.fi/OPUS-NLLB/v1/moses/hi-mag.txt.zip"
unzip hi-mag.txt.zip -d hi-mag/

# Maithili–Hindi (~550 K pairs, ~28 MB zip)
wget "https://object.pouta.csc.fi/OPUS-NLLB/v1/moses/hi-mai.txt.zip"
unzip hi-mai.txt.zip -d hi-mai/

cd ../..
```

Expected directory structure after unzipping:
```
input/nllb-parallel/
├── bho-hi/
│   ├── NLLB.bho-hi.bho
│   └── NLLB.bho-hi.hi
├── hi-mag/
│   ├── NLLB.hi-mag.mag
│   └── NLLB.hi-mag.hi
└── hi-mai/
    ├── NLLB.hi-mai.mai
    └── NLLB.hi-mai.hi
```

### HuggingFace Models (auto-downloaded on first use)

These models are downloaded automatically the first time you run a command that needs them.  No manual step is required, but the sizes below help you plan disk space and network time:

| Model | Size | Downloaded by | Cache location |
|-------|------|---------------|----------------|
| `google/muril-base-cased` | ~900 MB | `biembed-train` Phase 1 | `$BASE_DIR/cache/huggingface/hub/` |
| `aneuraz/awesome-align-with-co` | ~680 MB | `biembed-word-align` | `$BASE_DIR/cache/huggingface/hub/` |
| `sentence-transformers/LaBSE` | ~1.9 GB | `biembed-similarity --model labse` | `$BASE_DIR/cache/huggingface/hub/` |
| `fasttext/lid.176.bin` | ~900 KB | `setup_project.py --models` | `$BASE_DIR/models/fasttext/` |

Pre-download MuRIL before a training run (useful on HPC with no outbound internet on compute nodes):

```bash
# Shared artifact root for downloaded resources
export BASE_DIR="$HOME/nlp_resources"
export BHAASHIK_LOWRES_DATA_ROOT="$BASE_DIR"
export HF_HOME="$BASE_DIR/cache/huggingface"
export TRANSFORMERS_CACHE="$BASE_DIR/cache/transformers"

# Pre-cache MuRIL to $HF_HOME/hub/
python -c "
from transformers import AutoTokenizer, AutoModel
AutoTokenizer.from_pretrained('google/muril-base-cased')
AutoModel.from_pretrained('google/muril-base-cased')
print('MuRIL cached.')
"
```

On HPC or multi-project setups, keep HuggingFace downloads under the shared base directory:
```bash
export BASE_DIR="$HOME/nlp_resources"
export BHAASHIK_LOWRES_DATA_ROOT="$BASE_DIR"
export HF_HOME="$BASE_DIR/cache/huggingface"
export TRANSFORMERS_CACHE="$BASE_DIR/cache/transformers"
```

When shared corpora or pretrained resources are downloaded by `NLPLowResLangDataCollection`, point `BHAASHIK_LOWRES_DATA_ROOT` at the same root and consume those artifacts from there instead of duplicating downloads inside this repo.

---

## 4. Quick Verification

```bash
# Check core imports
# biembed is the preferred developer alias; bhaashik.embeddings is the BhaashikKit ecosystem path
python -c "
import bhaashik.embeddings   # BhaashikKit ecosystem path
import biembed               # preferred developer alias
from biembed import Config, EmbeddingPipeline
print('Core OK — version', biembed.__version__)
"

# Check GPU
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# Run tests (skip GPU and model-download tests for a fast check)
pytest -m "not slow and not requires_model and not requires_gpu"
# ⏱ HPC: 1–3 min | Titan V: 1–2 min | GTX 1070 laptop: 2–4 min | Colab: 2–5 min
```

---

## 5. Run the Training Pipeline

Once data and models are in place:

```bash
# Full pipeline — all 3 phases — mai-hin pair, Titan V
python scripts/train_bilingual_transformer.py \
    --corpus-src input/nllb-parallel/hi-mai/NLLB.hi-mai.mai \
    --corpus-tgt input/nllb-parallel/hi-mai/NLLB.hi-mai.hi \
    --use-parallel-for-training \
    --pair mai-hin \
    --phase all \
    --device cuda

# Smoke-test on CPU (small slice, no GPU needed)
python scripts/train_bilingual_transformer.py \
    --corpus-src input/nllb-parallel/hi-mai/NLLB.hi-mai.mai \
    --corpus-tgt input/nllb-parallel/hi-mai/NLLB.hi-mai.hi \
    --use-parallel-for-training \
    --pair mai-hin \
    --phase pretrain \
    --pretrain-epochs 1 \
    --max-train-samples 2000 \
    --no-fp16

# GTX 1070 laptop — reduced batch sizes + freeze NMT for alignment phase
python scripts/train_bilingual_transformer.py \
    --corpus-src input/nllb-parallel/hi-mai/NLLB.hi-mai.mai \
    --corpus-tgt input/nllb-parallel/hi-mai/NLLB.hi-mai.hi \
    --use-parallel-for-training \
    --pair mai-hin \
    --phase all \
    --device cuda \
    --pretrain-batch-size 8 \
    --nmt-batch-size 4 \
    --align-batch-size 4 \
    --freeze-nmt
```

Estimated total training times for a full 3-phase run on mai-hin (~550 K pairs):

| Hardware | Phase 1 DAPT | Phase 2 NMT | Phase 3 Align | Total |
|----------|:------------:|:-----------:|:-------------:|:-----:|
| HPC A100 (3+5+3 epochs) | ~1–2 h | ~2.5–5 h | ~1–2 h | **~5–9 h** |
| Titan V 12 GB (3+5+3 epochs) | ~2.5–4.5 h | ~5–10 h | ~2–4.5 h | **~10–19 h** |
| GTX 1070 8 GB (3+5+3 epochs) | ~4.5–9 h | ~10–20 h | ~4.5–9 h | **~19–38 h** |
| Colab T4 15 GB (3+5+3 epochs) | ~2–4 h | ~4–8 h | ~1.5–3.5 h | **~7.5–16 h** |

> Smaller pairs (bho-hin 356 K, hi-mag 328 K) are ~35–40% faster than the mai-hin estimates above.

---

## 6. Other CLIs (no training required)

### Language identification

```bash
# Rule-based Indic detector (no model download needed)
biembed-langid --input corpus.txt --backend indic --src-lang mai --tgt-lang hin

# Standard langid, filter to keep only Hindi lines
biembed-langid --input mixed.txt --filter-lang hi --keep-only --output hi_only.txt
```

### Sentence-pair similarity

```bash
# LaBSE (auto-downloads ~1.9 GB on first run) — threshold filters low-quality pairs
biembed-similarity --src src.txt --tgt tgt.txt --model labse --threshold 0.5 --stats

# Faster: project-trained FastText + Procrustes (no GPU needed)
biembed-similarity --src bho.txt --tgt hin.txt --model bilingual \
    --src-emb models/bilingual/bho-hin/fasttext.bho.bin \
    --tgt-emb models/bilingual/bho-hin/fasttext.hi.bin \
    --mapping models/bilingual/bho-hin/procrustes.bho-hi.npz
```

### Neural word alignment (new A3.final + NULL-reduction in v5.3)

```bash
# Basic: Pharaoh output to stdout (auto-downloads awesome-align ~680 MB on first run)
biembed-word-align --src bho.txt --tgt hin.txt

# GPU + A3.final output
biembed-word-align --src bho.txt --tgt hin.txt --device cuda \
    --format a3 --output alignments.A3.final

# A3.final with NULL-alignment reduction (recovers auxiliaries in verbal complexes)
biembed-word-align --src bho.txt --tgt hin.txt --format a3 --reduce-nulls \
    --null-reduce-strategy span --output alignments.A3.final

# Post-process an existing mgiza++ A3.final without re-running the aligner
biembed-word-align --a3-input mgiza.A3.final --reduce-nulls \
    --null-reduce-strategy span --null-reduce-window 3 \
    --output reduced.A3.final
```

> See [WORD_ALIGN_GUIDE.md](WORD_ALIGN_GUIDE.md) for a full explanation of NULL-alignment reduction strategies and A3.final format.

### Parallel corpus repair

```bash
# Single file
biembed-repair-corpus -i corpus.txt -s mai -t hin

# Directory: auto-pair files, DP alignment, merge output
biembed-repair-corpus -d corpora/ -s bho -t hin --alignment-method dp --merge
```

### Model merge + joint training (new in v5.2)

```bash
# Merge two monolingual models into a bilingual initialisation
biembed-merge-models \
    --src-model ai4bharat/IndicBERTv2-MLM-Sam-TLM \
    --tgt-model google/muril-base-cased \
    --output models/merged/bho-hin --strategy src_base

# Joint bilingual training on the merged model (single loop, no NMT decoder)
biembed-joint-train \
    --model models/merged/bho-hin \
    --parallel-src corpora/bho-hin/train.bho \
    --parallel-tgt corpora/bho-hin/train.hin \
    --src-lang bho --tgt-lang hin \
    --output models/joint/bho-hin
```

---

## 7. Next Steps

- Full installation details: [INSTALLATION.md](INSTALLATION.md)
- Hardware-specific setup: [SETUP_GUIDE.md](SETUP_GUIDE.md)
- Word alignment + NULL reduction: [WORD_ALIGN_GUIDE.md](WORD_ALIGN_GUIDE.md)
- Low-resource Indic alignment: [scripts/indic_lowres_alignment.md](../scripts/indic_lowres_alignment.md)
- Corpus repair guide: [CORPUS_REPAIR_GUIDE.md](CORPUS_REPAIR_GUIDE.md)
- Language ID guide: [LANGID_GUIDE.md](LANGID_GUIDE.md)
- Adversarial alignment: [ADVERSARIAL_ALIGNMENT_GUIDE.md](ADVERSARIAL_ALIGNMENT_GUIDE.md)
- Config references: `config.example.yaml`, `configs/joint_bilingual_alignment.example.yaml`
