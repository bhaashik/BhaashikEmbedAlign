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
- [Automated Setup](#automated-setup)
- [Building from Source](#building-from-source)
- [Troubleshooting](#troubleshooting)

---

## Quick Start (Conda - Recommended)

For researchers and developers who want a fully reproducible environment:

```bash
# 1. Clone the repository
git clone https://github.com/bhaashik/BilingualEmbeddings.git
cd BilingualEmbeddings

# 2. Create conda environment from file
conda env create -f environment.yml

# 3. Activate the environment
conda activate BilingualEmbeddings

# 4. Run automated setup (downloads models, data, etc.)
python setup_project.py --all

# 5. Verify installation
python setup_project.py --verify

# 6. Run tests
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
git clone https://github.com/bhaashik/BilingualEmbeddings.git
cd BilingualEmbeddings

# Create conda environment from YAML file
conda env create -f environment.yml

# Activate environment
conda activate BilingualEmbeddings
```

#### Step 3: Automated Setup

```bash
# Download models and setup directories
python setup_project.py --all

# Or setup specific components:
python setup_project.py --models --nltk --data
```

#### Step 4: Verify Installation

```bash
python setup_project.py --verify
pytest
```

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
git clone https://github.com/bhaashik/BilingualEmbeddings.git
cd BilingualEmbeddings

# Option A: Minimal installation (core features only)
pip install -r requirements.txt
pip install -e .

# Option B: Full installation (all features)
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
python setup_project.py --all
python setup_project.py --verify
```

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
# For CUDA 11.8:
pip install torch --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1:
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Verify GPU is available
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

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
python -c "import bilingual_embeddings; print(bilingual_embeddings.__version__)"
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
    import glotlid
    print("✓ GlotLID available")
except ImportError:
    print("- GlotLID not installed (optional)")

# Test main package
import bilingual_embeddings
from bilingual_embeddings import Config, EmbeddingPipeline
print("✓ BilingualEmbeddings package working")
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

## Automated Setup

The `setup_project.py` script automates common setup tasks:

### Usage

```bash
# Show help
python setup_project.py --help

# Setup everything
python setup_project.py --all

# Setup specific components
python setup_project.py --models      # Download language ID models
python setup_project.py --nltk        # Download NLTK data
python setup_project.py --spacy       # Download spaCy models
python setup_project.py --data        # Create directories and sample data

# Verify installation
python setup_project.py --verify

# Run tests
python setup_project.py --test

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
- ✓ Optionally runs tests

---

## Building from Source

### Build Wheel Package

```bash
# Install build tools
pip install build twine

# Build wheel and source distribution
python -m build

# Output in dist/:
# - bilingual_embeddings-2.0.0-py3-none-any.whl
# - bilingual_embeddings-2.0.0.tar.gz
```

### Install Wheel

```bash
# Install the built wheel
pip install dist/bilingual_embeddings-2.0.0-py3-none-any.whl

# Or install with specific features
pip install "dist/bilingual_embeddings-2.0.0-py3-none-any.whl[all]"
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
FileNotFoundError: [Errno 2] No such file or directory: '~/.fasttext/lid.176.bin'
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

2. **Search issues**: [GitHub Issues](https://github.com/bhaashik/BilingualEmbeddings/issues)

3. **Ask questions**: [GitHub Discussions](https://github.com/bhaashik/BilingualEmbeddings/discussions)

4. **Report bugs**: [Create an issue](https://github.com/bhaashik/BilingualEmbeddings/issues/new)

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
git pull origin main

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
rm -rf ~/.bilingual_embeddings
rm -rf ~/.cache/bilingual_embeddings
rm -rf ~/.cache/glotlid
rm -rf ~/.fasttext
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

**Questions?** Open an issue on [GitHub](https://github.com/bhaashik/BilingualEmbeddings/issues) or check [GitHub Discussions](https://github.com/bhaashik/BilingualEmbeddings/discussions).
