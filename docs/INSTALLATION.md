# BilingualEmbeddings - Installation Guide

Complete installation guide for BilingualEmbeddings framework on different platforms and environments.

## Table of Contents

- [Quick Start (Conda - Recommended)](#quick-start-conda-recommended)
- [Installation Methods](#installation-methods)
  - [Method 1: Conda Environment (Recommended)](#method-1-conda-environment-recommended)
  - [Method 2: pip + virtualenv](#method-2-pip--virtualenv)
  - [Method 3: Docker (Coming Soon)](#method-3-docker-coming-soon)
- [Platform-Specific Instructions](#platform-specific-instructions)
- [Installing Optional Components](#installing-optional-components)
- [Verifying Installation](#verifying-installation)
- [Running Tests After Installation](#running-tests-after-installation)
- [Automated Setup](#automated-setup)
- [Building from Source](#building-from-source)
- [Troubleshooting](#troubleshooting)

---

## Estimated Setup Times by Hardware

These are wall-clock estimates for a first-time install on a clean machine.  Times assume a stable broadband connection (~100 Mbps).  Conda environment creation is heavily I/O-bound; HPC clusters with network filesystems (NFS/Lustre) are often *slower* than local-SSD machines despite having more cores.

| Step | HPC (NFS, A100) | Titan V desktop | GTX 1070 laptop (i7, 32 GB RAM) | Colab (T4 GPU) |
|------|:-----------:|:---------------:|:---:|:----:|
| `conda env create -f environment.yml` | 15–30 min | 5–15 min | 12–25 min | — ¹ |
| `pip install -e ".[all]"` (pip path) | 4–10 min | 3–8 min | 6–15 min | 4–8 min |
| `python setup_project.py --all` | 1–3 min | 2–5 min | 2–6 min | 1–2 min |
| `pytest` (full test suite) | 3–8 min | 2–5 min | 5–12 min | 4–10 min |
| **Total (conda path)** | **20–40 min** | **10–25 min** | **20–45 min** | — |
| **Total (pip path)** | **8–20 min** | **7–18 min** | **14–33 min** | **9–20 min** |

¹ Colab resets between sessions; use the `pip install` path (see [Method 2](#method-2-pip--virtualenv) or the Colab notebook cells).  The conda path is not recommended on Colab.

---

## Quick Start (Conda - Recommended)

For researchers and developers who want a fully reproducible environment:

```bash
# 1. Clone the repository
git clone --branch refactor/corpus-alignment --single-branch https://github.com/bhaashik/BhaashikEmbedAlign.git BilingualEmbeddings
cd BilingualEmbeddings

# 2. Create conda environment from file
# ⏱ HPC: 15–30 min | Titan V: 5–15 min | GTX 1070 laptop: 12–25 min
conda env create -f environment.yml

# 3. Activate the environment
conda activate BilingualEmbeddings

# 4. Run automated setup (downloads models, data, etc.)
#    Also runs smoke tests at the end — expect "146 passed, ~27 skipped, 0 failed"
# ⏱ All platforms: 1–6 min  (FastText model ~900 KB + NLTK data)
python setup_project.py --all

# 5. Verify installation
python setup_project.py --verify

# 6. (Optional) Full test suite with coverage
# ⏱ HPC: 3–8 min | Titan V: 2–5 min | GTX 1070 laptop: 5–12 min | Colab: 4–10 min
pytest

# 7. Try an example
python examples/basic_usage.py
```

**Done!** You're ready to use BilingualEmbeddings.

---

## Installation Methods

### Method 1: Conda Environment (Recommended)

Best for: Reproducible research, data science, GPU computing

#### Step 1: Install Miniconda/Anaconda

If you don't have conda installed:

```bash
# Download Miniconda (Linux)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# Download Miniconda (macOS)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.sh
bash Miniconda3-latest-MacOSX-x86_64.sh

# Windows: Download from https://docs.conda.io/en/latest/miniconda.html
```

#### Step 2: Create Environment

```bash
# Clone repository
git clone --branch refactor/corpus-alignment --single-branch https://github.com/bhaashik/BhaashikEmbedAlign.git BilingualEmbeddings
cd BilingualEmbeddings

# Create conda environment from YAML file
# ⏱ HPC (NFS): 15–30 min | Titan V desktop: 5–15 min | GTX 1070 laptop: 12–25 min
# Tip: on HPC, run this in an interactive job node, not the login node.
conda env create -f environment.yml

# Activate environment
conda activate BilingualEmbeddings
```

#### Step 3: Automated Setup

```bash
# Download models and setup directories
# ⏱ All hardware: 1–6 min  (network-bound; faster on HPC/Colab with datacenter links)
python setup_project.py --all

# Or setup specific components:
python setup_project.py --models --nltk --data
```

#### Step 4: Verify Installation

```bash
python setup_project.py --verify

# ⏱ pytest: HPC 3–8 min | Titan V 2–5 min | GTX 1070 laptop 5–12 min
pytest

---

### Method 2: pip + virtualenv

Best for: Quick testing, CI/CD pipelines, lightweight installations

#### Step 1: Create Virtual Environment

```bash
# Python 3.8+ required
python3 --version  # Check version

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On Linux/macOS:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

#### Step 2: Install Package

```bash
# Clone repository
git clone --branch refactor/corpus-alignment --single-branch https://github.com/bhaashik/BhaashikEmbedAlign.git BilingualEmbeddings
cd BilingualEmbeddings

# Option A: Minimal installation (core features only)
# ⏱ HPC: 2–5 min | Titan V: 2–4 min | GTX 1070 laptop: 3–7 min | Colab: 1–3 min
pip install -r requirements.txt
pip install -e .

# Option B: Full installation (all features)
# ⏱ HPC: 4–10 min | Titan V: 3–8 min | GTX 1070 laptop: 6–15 min | Colab: 4–8 min
pip install -r requirements-full.txt
pip install -e .

# Option C: Install with specific features
pip install -e ".[transformers,langid,corpus-repair]"

# Option D: Development installation
pip install -r requirements-dev.txt
pip install -e .
```

#### Step 3: Setup and Verify

```bash
# ⏱ 1–6 min on all hardware
python setup_project.py --all
python setup_project.py --verify

---

### Method 3: Docker (Coming Soon)

Docker support is planned for future releases.

---

## Platform-Specific Instructions

### Linux (Ubuntu/Debian)

```bash
# Install system dependencies
sudo apt-get update
sudo apt-get install -y \
    python3-dev \
    python3-pip \
    build-essential \
    git \
    wget

# For Java integration (optional)
sudo apt-get install -y openjdk-11-jdk

# Follow Method 1 or Method 2 above
```

### macOS

```bash
# Install Homebrew if not installed
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install Python
brew install python@3.10

# For Java integration (optional)
brew install openjdk@11

# Follow Method 1 or Method 2 above
```

### Windows

**Recommended: Use WSL2 (Windows Subsystem for Linux)**

```powershell
# 1. Enable WSL2
wsl --install

# 2. Install Ubuntu from Microsoft Store

# 3. Inside WSL2, follow Linux instructions above
```

**Alternative: Native Windows**

1. Install Python 3.8+ from [python.org](https://www.python.org/downloads/)
2. Install Git from [git-scm.com](https://git-scm.com/download/win)
3. Open Command Prompt or PowerShell and follow Method 2 above

### WSL2 (Current Development Environment)

This project is developed on WSL2 Ubuntu. For optimal compatibility:

```bash
# Inside WSL2 Ubuntu
conda env create -f environment.yml
conda activate BilingualEmbeddings
python setup_project.py --all
```

**Note**: The project uses Windows paths mounted in WSL2:
```
/mnt/d/Dropbox/.../BilingualEmbeddings
```

---

## Installing Optional Components

### Feature Groups

Install specific feature groups based on your needs:

```bash
# Transformer-based embeddings (BERT, mBERT)
pip install -e ".[transformers]"

# Advanced language identification
pip install -e ".[langid]"

# Corpus repair and similarity models
pip install -e ".[corpus-repair]"

# Advanced visualization (UMAP)
pip install -e ".[visualization]"

# Advanced NLP (NLTK, spaCy)
pip install -e ".[nlp]"

# Java interoperability
pip install -e ".[java]"

# Django REST API
pip install -e ".[django]"

# Development tools
pip install -e ".[dev]"

# Documentation tools
pip install -e ".[docs]"

# Jupyter notebook support
pip install -e ".[jupyter]"

# Everything
pip install -e ".[all]"
```

### GPU Support

For GPU acceleration with PyTorch:

```bash
# Check CUDA version
nvidia-smi

# Install PyTorch with CUDA support
# For CUDA 11.8 (GTX 1070 laptop uses CUDA 11.8):
# ⏱ HPC: 3–6 min | Titan V / GTX 1070 laptop: 4–8 min | Colab: 2–4 min  (~2 GB wheel)
pip install torch --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1 (Titan V desktop uses CUDA 12.1):
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Verify GPU is available
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

> **Hardware notes:**
> - **Titan V** (Volta, CC 7.0, CUDA 12.1): use `cu121` wheel; supports `float16`.
> - **GTX 1070 laptop** (Pascal, CC 6.1, CUDA 11.8): use `cu118` wheel; supports `float16` only — never use `bfloat16`.
> - **Colab T4** (Turing, CC 7.5): default Colab runtime already has PyTorch installed; skip this step.
> - **HPC A100/V100**: load the matching CUDA module first (`module load cuda/12.x`) then run the pip install.

### Language Models

Download language-specific models:

```bash
# spaCy models
python -m spacy download en_core_web_sm  # English
python -m spacy download xx_ent_wiki_sm  # Multilingual

# NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

# FastText language ID model (automatic via setup_project.py)
python setup_project.py --models
```

---

## Verifying Installation

### Quick Verification

```bash
# Run verification script
python setup_project.py --verify

# Run tests
pytest

# Check package version
python -c "import biembed; print(biembed.__version__)"
```

### Manual Verification

```python
# Test imports
python3 << EOF
import numpy as np
import scipy
import gensim
import sklearn
import matplotlib
import yaml
import langid

print("✓ All core packages imported successfully")

# Test optional packages
try:
    import transformers
    import torch
    print("✓ Transformers and PyTorch available")
except ImportError:
    print("- Transformers not installed (optional)")

try:
    from bilingual_embeddings.langid.glotlid_backend import GlotLIDFastText
    print("✓ GlotLID-compatible fallback available")
except ImportError:
    print("- GlotLID fallback dependencies not installed (optional)")

# Test main package
# biembed is the preferred developer import; bhaashik.embeddings is the BhaashikKit ecosystem path
import bhaashik.embeddings   # BhaashikKit ecosystem path
import biembed               # preferred developer alias
from biembed import Config, EmbeddingPipeline
print("✓ BilingualEmbeddings package aliases working")
EOF
```

### Run Example

```bash
# Create sample data
python examples/create_sample_data.py

# Run basic example
python examples/basic_usage.py

# If successful, you should see output about training embeddings
```

---

## Running Tests After Installation

Run the test suite on every new system to confirm that the installed environment
actually works, and to identify which optional components are missing.  The suite
is written so that missing libraries or absent models cause individual tests to
**skip** rather than fail, so a clean install always produces zero failures even
if not every optional feature is available.

### Quick start

```bash
# Fastest check — no model downloads, no GPU, finishes in < 30 s
python setup_project.py --test

# Same thing, directly with pytest
pytest -m "not slow and not requires_model and not requires_gpu" --no-cov -q

# Full suite — all tests, some skips expected
python setup_project.py --test-full

# Full suite directly (coverage included)
pytest
```

`--all` (the standard first-time setup command) automatically runs the smoke
suite at the end, so you normally get a test run for free:

```bash
python setup_project.py --all   # setup + smoke tests in one step
```

### Test markers

Tests are tagged with markers that control when they run:

| Marker | Meaning | Skipped automatically by `--test` |
|--------|---------|-----------------------------------|
| *(none)* | Core logic — always runs | No |
| `slow` | Takes >10 s (large corpus, long training loop) | Yes |
| `requires_model` | Needs a downloaded model file (FastText LID, mBERT, etc.) | Yes |
| `requires_gpu` | Must run on CUDA hardware | Yes |

Filter markers yourself:

```bash
pytest -m "not slow"                                    # skip only slow tests
pytest -m "not requires_model and not requires_gpu"     # skip model + GPU tests
pytest -m requires_model                                # run only model tests (after --models)
```

### Understanding the skip summary

After every run, `setup_project.py --test` (and `--test-full`) prints a
categorised skip summary with suggested remediation commands:

```
[INFO] Skip summary (run the suggested commands to reduce skips):
  transformers/PyTorch                →  pip install -e ".[transformers]"
  GlotLID (langid)                    →  pip install -e ".[langid]"
  model download                      →  python setup_project.py --models
  GPU hardware                            (only runs on CUDA hardware)
  3 parametric/intentional skip(s)        (normal — no action needed)
```

Parametric skips are intentional: they occur in parametrised tests that check
hardware-specific behaviour (e.g. "only applies to GTX 1070 setting") and do
not represent missing functionality.

### Progressive installation

Install optional feature groups one at a time and re-run tests to verify each:

```bash
# Step 1: core tests (always pass on a fresh install)
python setup_project.py --test

# Step 2: add transformer-based word alignment
pip install -e ".[transformers]"
python setup_project.py --test

# Step 3: add language identification backends
pip install -e ".[langid]"
python setup_project.py --test

# Step 4: add LaBSE / corpus-repair similarity models
pip install -e ".[corpus-repair]"
python setup_project.py --test

# Step 5: download language ID models (needed for requires_model tests)
python setup_project.py --models
pytest -m requires_model --no-cov -q

# Step 6: full suite with coverage
pytest
```

### Expected results on a minimal install

On a bare `pip install -e .` (no optional groups):

```
146 passed, 27 skipped   ← target; 0 failures
```

After installing all optional groups (`pip install -e ".[all]"`):

```
146 passed, 27 skipped   ← parametric skips remain (intentional)
```

The 27 skips that always remain are parametrised test variants that only apply
to a specific hardware profile or are explicitly guarded behind
`requires_model`/`requires_gpu` markers.

---

## Automated Setup

The `setup_project.py` script automates common setup tasks.  All downloaded
artifacts (FastText models, HuggingFace cache, GlotLID) are stored under
`$BASE_DIR` (defaults to `~/nlp_resources`).  Set `BASE_DIR` before running
to share downloads with other projects or with the `NLPLowResLangDataCollection`
project:

```bash
# Optional — point at an existing shared nlp_resources root
export BASE_DIR="$HOME/nlp_resources"
export BHAASHIK_LOWRES_DATA_ROOT="$BASE_DIR"   # shared with NLPLowResLangDataCollection
export HF_HOME="$BASE_DIR/cache/huggingface"
export TRANSFORMERS_CACHE="$BASE_DIR/cache/transformers"
```

### Usage

```bash
# Show help
python setup_project.py --help

# Setup everything (includes smoke tests at the end)
python setup_project.py --all

# Setup specific components
python setup_project.py --models      # Download language ID models
python setup_project.py --nltk        # Download NLTK data
python setup_project.py --spacy       # Download spaCy models
python setup_project.py --data        # Create directories and sample data

# Verify installation
python setup_project.py --verify

# Run smoke tests (fast — no model downloads or GPU required)
python setup_project.py --test

# Run full test suite (expects skips for missing optional libraries)
python setup_project.py --test-full

# Custom spaCy models
python setup_project.py --spacy --spacy-models en_core_web_sm de_core_news_sm
```

### What It Does

- ✓ Downloads FastText language ID model (~900 KB)
- ✓ Sets up GlotLID model cache directory
- ✓ Downloads NLTK data (punkt, stopwords, wordnet)
- ✓ Downloads spaCy models (optional)
- ✓ Creates project directories (data/, output/, models/, logs/)
- ✓ Creates sample data files
- ✓ Copies config.example.yaml to config.yaml
- ✓ Verifies all dependencies are installed
- ✓ Runs smoke tests and prints a categorised skip summary with suggested fixes

---

## Building from Source

### Build Wheel Package

```bash
# Install build tools
pip install build twine

# Build wheel and source distribution
python -m build

# Output in dist/:
# - bilingual_embeddings-5.2.0-py3-none-any.whl
# - bilingual_embeddings-5.2.0.tar.gz
```

### Install Wheel

```bash
# Install the built wheel
pip install dist/bilingual_embeddings-5.2.0-py3-none-any.whl

# Or install with specific features
pip install "dist/bilingual_embeddings-5.2.0-py3-none-any.whl[all]"
```

### Upload to PyPI (Maintainers)

```bash
# Test PyPI
python -m twine upload --repository testpypi dist/*

# Production PyPI
python -m twine upload dist/*
```

---

## Troubleshooting

### Common Issues

#### 1. Python Version Error

```
Error: Python 3.8+ required
```

**Solution**: Install Python 3.8 or higher
```bash
python3 --version  # Check version
# If < 3.8, install newer version
```

#### 2. Conda Environment Not Found

```
Error: EnvironmentNameNotFound: Could not find conda environment: BilingualEmbeddings
```

**Solution**: Create the environment first
```bash
conda env create -f environment.yml
```

#### 3. PyTorch CUDA Mismatch

```
Error: RuntimeError: CUDA error: no kernel image is available for execution on the device
```

**Solution**: Reinstall PyTorch matching your CUDA version
```bash
# Check CUDA version
nvidia-smi

# Install matching PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu118  # For CUDA 11.8
```

#### 4. Module Import Error

```
ImportError: No module named 'bilingual_embeddings'
```

**Solution**: Install package in editable mode
```bash
pip install -e .
```

#### 5. GlotLID Download Error

```
Error downloading GlotLID model
```

**Solution**: Check internet connection and try manually:
```bash
python -c "import glotlid; model = glotlid.LanguageIdentification()"
```

#### 6. FastText Model Not Found

```
FileNotFoundError: [Errno 2] No such file or directory: '$BASE_DIR/models/fasttext/lid.176.bin'
```

**Solution**: Run automated setup
```bash
python setup_project.py --models
```

#### 7. Permission Denied (Linux/macOS)

```
PermissionError: [Errno 13] Permission denied
```

**Solution**: Don't use sudo with pip. Use virtual environment or conda.

#### 8. Out of Memory Error

```
RuntimeError: CUDA out of memory
```

**Solution**: Reduce batch size or use CPU
```python
config.set('mapping.adversarial.batch_size', 16)  # Reduce from 32
config.set('mapping.adversarial.device', 'cpu')   # Use CPU
```

### Getting Help

1. **Check documentation**:
   - README.md
   - QUICKSTART.md
   - CLAUDE.md
   - Specific guides (LANGID_GUIDE.md, CORPUS_REPAIR_GUIDE.md, etc.)

2. **Search issues**: [GitHub Issues](https://github.com/bhaashik/BhaashikEmbedAlign/issues)

3. **Ask questions**: [GitHub Discussions](https://github.com/bhaashik/BhaashikEmbedAlign/discussions)

4. **Report bugs**: [Create an issue](https://github.com/bhaashik/BhaashikEmbedAlign/issues/new)

---

## Environment Export (For Sharing)

### Export Conda Environment

```bash
# Export environment to share with others
conda env export > environment_exact.yml

# Export without builds (more portable)
conda env export --no-builds > environment_portable.yml

# Export only explicitly installed packages
conda env export --from-history > environment_minimal.yml
```

### Export pip Requirements

```bash
# Exact versions
pip freeze > requirements_frozen.txt

# For sharing
pip list --format=freeze > requirements_export.txt
```

---

## Updating the Package

```bash
# Update to latest version
cd BilingualEmbeddings
git branch --show-current  # Expect refactor/corpus-alignment
git pull --ff-only

# Update conda environment
conda env update -f environment.yml --prune

# Or update pip packages
pip install --upgrade -r requirements-full.txt

# Reinstall package
pip install -e . --upgrade
```

---

## Uninstallation

```bash
# Remove conda environment
conda deactivate
conda env remove -n BilingualEmbeddings

# Or remove pip virtual environment
deactivate
rm -rf venv/

# Remove downloaded models and cache
export BASE_DIR="${BASE_DIR:-$HOME/nlp_resources}"
rm -rf "$BASE_DIR/cache/bilingual_embeddings"
rm -rf "$BASE_DIR/cache/glotlid"
rm -rf "$BASE_DIR/models/bilingual_embeddings"
rm -rf "$BASE_DIR/models/fasttext"
```

---

## Next Steps

After successful installation:

1. **Read the quick start guide**: [QUICKSTART.md](QUICKSTART.md)
2. **Run examples**: Check `examples/` directory
3. **Configure your project**: Copy and edit `config.example.yaml`
4. **Read feature guides**:
   - [LANGID_GUIDE.md](LANGID_GUIDE.md) - Language identification
   - [CORPUS_REPAIR_GUIDE.md](CORPUS_REPAIR_GUIDE.md) - Corpus repair
   - [ADVERSARIAL_ALIGNMENT_GUIDE.md](ADVERSARIAL_ALIGNMENT_GUIDE.md) - Adversarial alignment

5. **For developers**: Read [CLAUDE.md](CLAUDE.md) for development setup

---

**Questions?** Open an issue on [GitHub](https://github.com/bhaashik/BhaashikEmbedAlign/issues) or check [GitHub Discussions](https://github.com/bhaashik/BhaashikEmbedAlign/discussions).
