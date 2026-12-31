# BilingualEmbeddings - Complete Setup Guide for Researchers

This guide provides step-by-step instructions for setting up a fully reproducible BilingualEmbeddings environment on any computer. Perfect for researchers who need to share their work or set up the project on multiple machines.

## Quick Setup (3 Commands)

If you just want to get started quickly:

```bash
git clone --branch refactor/corpus-alignment --single-branch https://github.com/bhaashik/BhaashikEmbedAlign.git BilingualEmbeddings && cd BilingualEmbeddings
# ⏱ HPC: 15–30 min | Titan V: 5–15 min | GTX 1070 laptop: 12–25 min | Colab: use pip (see below)
conda env create -f environment.yml && conda activate BilingualEmbeddings
# ⏱ 1–6 min on all hardware
python setup_project.py --all && python examples/basic_usage.py
```

**Colab / pip-only alternative** (paste into a notebook cell):
```bash
# ⏱ Colab T4: 4–8 min  (must re-run each session — Colab resets on disconnect)
pip install -e ".[all]" && python setup_project.py --all
```

## What's Included in This Repository

This project includes everything you need for a reproducible setup:

### 📦 Package Configuration Files
- **`pyproject.toml`** - Modern Python packaging (PEP 518/621)
- **`setup.py`** - Legacy setup for backwards compatibility
- **`environment.yml`** - Conda environment specification (fully reproducible)
- **`requirements.txt`** - Minimal core dependencies
- **`requirements-full.txt`** - All dependencies with version pins
- **`requirements-dev.txt`** - Development dependencies
- **`requirements-adversarial.txt`** - Adversarial alignment dependencies
- **`MANIFEST.in`** - Package data inclusion rules

### 🤖 Automation Scripts
- **`setup_project.py`** - Automated setup script
  - Downloads FastText language ID models
  - Sets up GlotLID cache
  - Downloads NLTK data
  - Creates project directories
  - Creates sample data
  - Verifies installation
  - Runs tests

### 📚 Documentation
- **`INSTALLATION.md`** - Complete installation guide (all platforms)
- **`README.md`** - Main project documentation
- **`CLAUDE.md`** - Development guide for Claude Code
- **`QUICKSTART.md`** - Quick start guide
- **Feature-specific guides**: LANGID_GUIDE.md, CORPUS_REPAIR_GUIDE.md, etc.

## Installation Methods

### Method 1: Conda (Recommended for Research)

**Best for**: Reproducible research, sharing environments, GPU computing

#### Why Conda?
- ✅ Fully reproducible across different machines
- ✅ Handles both Python and system dependencies
- ✅ Easy environment export/import
- ✅ Better for scientific computing packages
- ✅ Includes CUDA/GPU support configuration

#### Steps:

```bash
# 1. Install Miniconda (if not installed)
# ⏱ ~2–3 min on all hardware
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# 2. Clone repository  (~few seconds)
git clone --branch refactor/corpus-alignment --single-branch https://github.com/bhaashik/BhaashikEmbedAlign.git BilingualEmbeddings
cd BilingualEmbeddings

# 3. Create environment from YAML
# ⏱ HPC (NFS filesystem): 15–30 min
# ⏱ Titan V desktop (local SSD):  5–15 min
# ⏱ GTX 1070 laptop (i7, 32 GB):  12–25 min
# ⏱ Colab T4: not recommended — use pip install instead (see Method 2)
# Tip on HPC: submit as a short interactive job, not from the login node.
conda env create -f environment.yml

# 4. Activate environment  (~instant)
conda activate BilingualEmbeddings

# 5. Run automated setup
# ⏱ All platforms: 1–6 min  (downloads ~10 MB of models and NLTK data)
python setup_project.py --all

# 6. Verify everything works
python setup_project.py --verify

# ⏱ HPC: 3–8 min | Titan V: 2–5 min | GTX 1070 laptop: 5–12 min | Colab T4: 4–10 min
pytest
```

**Environment created!** It includes:
- Python 3.10
- PyTorch with CPU/GPU support
- All NLP libraries (Gensim, Transformers, etc.)
- Visualization tools (matplotlib, seaborn, umap)
- Development tools (pytest, black, mypy)
- Jupyter notebook support

### Method 2: pip + virtualenv

**Best for**: Quick testing, CI/CD, lightweight installations, Google Colab

```bash
# 1. Create virtual environment  (~instant)
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. Clone repository  (~few seconds)
git clone --branch refactor/corpus-alignment --single-branch https://github.com/bhaashik/BhaashikEmbedAlign.git BilingualEmbeddings
cd BilingualEmbeddings

# 3. Install package with dependencies
# Option A: Minimal (core only)
# ⏱ HPC: 2–5 min | Titan V: 2–4 min | GTX 1070 laptop: 3–7 min | Colab T4: 1–3 min
pip install -r requirements.txt && pip install -e .

# Option B: Full (all features — includes PyTorch, transformers, sentence-transformers)
# ⏱ HPC: 4–10 min | Titan V: 3–8 min | GTX 1070 laptop: 6–15 min | Colab T4: 4–8 min
pip install -r requirements-full.txt && pip install -e .

# Option C: Specific features
pip install -e ".[transformers,langid,corpus-repair]"

# 4. Run automated setup
# ⏱ All platforms: 1–6 min
python setup_project.py --all
```

## Automated Setup Script Usage

The `setup_project.py` script automates common setup tasks:

### Basic Usage

```bash
# Show all options
python setup_project.py --help

# Complete setup (recommended for first-time)
python setup_project.py --all

# Just download models
python setup_project.py --models

# Just download NLTK data
python setup_project.py --nltk

# Just create directories and sample data
python setup_project.py --data

# Just verify installation
python setup_project.py --verify

# Run tests after setup
python setup_project.py --test
```

### Advanced Usage

```bash
# Setup specific spaCy models
python setup_project.py --spacy --spacy-models en_core_web_sm de_core_news_sm

# Setup with custom config
python setup_project.py --all --config my_config.yaml

# Combine multiple options
python setup_project.py --models --nltk --data --verify --test
```

### What the Script Does

When you run `python setup_project.py --all`:

1. ✓ **Downloads FastText model** (~900 KB)
   - Model: lid.176.bin (176 languages)
   - Location: `$BASE_DIR/models/fasttext/lid.176.bin`

2. ✓ **Sets up GlotLID cache**
   - Cache location: `$BASE_DIR/cache/glotlid/`
   - Models downloaded on first use

3. ✓ **Downloads NLTK data**
   - punkt (sentence tokenizer)
   - stopwords
   - wordnet
   - averaged_perceptron_tagger

4. ✓ **Downloads spaCy models** (optional)
   - en_core_web_sm (English)
   - xx_ent_wiki_sm (Multilingual)

5. ✓ **Creates project directories**
   - `data/parallel/` - Parallel corpora
   - `data/monolingual/` - Monolingual corpora
   - `data/comparable/` - Comparable corpora
   - `data/dictionaries/` - Bilingual dictionaries
   - `output/` - Generated outputs
   - `models/embeddings/` - Trained embeddings
   - `models/langid/` - Language ID models
   - `logs/` - Log files

6. ✓ **Creates sample data**
   - `data/sample_parallel.tsv` - Sample parallel corpus
   - `config.yaml` - Configuration file (from template)

7. ✓ **Verifies installation**
   - Checks all required packages
   - Tests optional packages
   - Verifies bilingual_embeddings package

External downloads use a shared base directory:

```bash
export BASE_DIR="$HOME/nlp_resources"
```

Repo-local outputs such as `models/bilingual/` remain inside the project checkout.

8. ✓ **Runs tests** (if --test specified)

## Feature Groups

Install only what you need with feature groups:

```bash
# Core package (always installed)
pip install -e .

# Transformer models (BERT, mBERT)
pip install -e ".[transformers]"

# Advanced language identification (GlotLID, FastText, Lingua)
pip install -e ".[langid]"

# Corpus repair (LaBSE, LASER, sentence-transformers)
pip install -e ".[corpus-repair]"

# Advanced visualization (UMAP)
pip install -e ".[visualization]"

# NLP tools (NLTK, spaCy)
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

## GPU Support

For GPU acceleration with PyTorch:

```bash
# Check your CUDA version
nvidia-smi

# Install PyTorch with CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118

# Install PyTorch with CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Verify GPU is available
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

The `environment.yml` file automatically installs PyTorch with CUDA support from the pytorch channel.

## Verifying Your Installation

### Quick Verification

```bash
# Run verification script
python setup_project.py --verify
```

This checks:
- ✓ Core packages (numpy, scipy, gensim, etc.)
- ✓ Optional packages (transformers, torch, glotlid, etc.)
- ✓ bilingual_embeddings package

### Manual Verification

```python
# Test basic imports
python3 << 'EOF'
import bilingual_embeddings
from bilingual_embeddings import Config, EmbeddingPipeline

config = Config()
print(f"✓ BilingualEmbeddings loaded successfully")
print(f"  Version: {getattr(bilingual_embeddings, '__version__', 'dev')}")
EOF
```

### Run Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=bilingual_embeddings --cov-report=html

# Run specific test
pytest tests/test_config.py -v
```

### Try an Example

```bash
# Create sample data
python examples/create_sample_data.py

# Run basic example
python examples/basic_usage.py

# If successful, you should see:
# - Loading data
# - Training embeddings
# - Generating dictionary
# - Output saved to ./output/
```

## Building the Package

### Build Wheel

```bash
# Install build tools
pip install build wheel setuptools

# Build wheel and source distribution
python -m build

# Output in dist/:
# - bilingual_embeddings-2.0.0-py3-none-any.whl
# - bilingual-embeddings-2.0.0.tar.gz
```

### Install Wheel

```bash
# Install the wheel
pip install dist/bilingual_embeddings-2.0.0-py3-none-any.whl

# Or with features
pip install "dist/bilingual_embeddings-2.0.0-py3-none-any.whl[all]"
```

## Sharing Your Environment

### For Conda Users

```bash
# Export exact environment (all packages with versions)
conda env export > environment_exact.yml

# Export portable environment (no builds)
conda env export --no-builds > environment_portable.yml

# Export minimal environment (only explicitly installed)
conda env export --from-history > environment_minimal.yml

# Share the file with colleagues
# They can recreate with:
# conda env create -f environment_exact.yml
```

### For pip Users

```bash
# Export installed packages
pip freeze > requirements_frozen.txt

# Share the file with colleagues
# They can recreate with:
# pip install -r requirements_frozen.txt
```

## Platform-Specific Notes

### Linux (Ubuntu/Debian)

```bash
# Install system dependencies
sudo apt-get update
sudo apt-get install -y python3-dev build-essential git

# For Java integration
sudo apt-get install -y openjdk-11-jdk

# Then follow Method 1 or Method 2
```

### macOS

```bash
# Install Homebrew
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install Python
brew install python@3.10

# For Java integration
brew install openjdk@11

# Then follow Method 1 or Method 2
```

### Windows

**Recommended: Use WSL2**

```powershell
# Install WSL2
wsl --install

# Install Ubuntu from Microsoft Store
# Then follow Linux instructions inside WSL2
```

**Alternative: Native Windows**
1. Install Python 3.10+ from [python.org](https://www.python.org/downloads/)
2. Install Git from [git-scm.com](https://git-scm.com/download/win)
3. Follow Method 2 (pip + virtualenv)

### WSL2 (Current Development Environment)

This project is developed on WSL2 Ubuntu with Conda:

```bash
# Inside WSL2
conda env create -f environment.yml
conda activate BilingualEmbeddings
python setup_project.py --all
```

Project path in WSL2:
```
/mnt/d/Dropbox/.../BilingualEmbeddings
```

## Troubleshooting

### "ModuleNotFoundError: No module named 'bilingual_embeddings'"

**Solution**: Install package in editable mode
```bash
pip install -e .
```

### "FileNotFoundError: lid.176.bin"

**Solution**: Run automated setup
```bash
python setup_project.py --models
```

### "CUDA out of memory"

**Solution**: Reduce batch size or use CPU
```python
config.set('mapping.adversarial.batch_size', 16)
config.set('mapping.adversarial.device', 'cpu')
```

### Permission denied errors

**Solution**: Don't use sudo with pip. Use virtual environment.

### Build fails

**Solution**: Clean and rebuild
```bash
rm -rf build dist *.egg-info
python -m build --no-isolation
```

## Next Steps

After successful installation:

1. **Quick Start**: Read [QUICKSTART.md](QUICKSTART.md)
2. **Try Examples**: Check `examples/` directory
3. **Configure**: Copy and edit `config.yaml`
4. **Read Guides**:
   - [LANGID_GUIDE.md](LANGID_GUIDE.md) - Language identification
   - [CORPUS_REPAIR_GUIDE.md](CORPUS_REPAIR_GUIDE.md) - Corpus repair
   - [ADVERSARIAL_ALIGNMENT_GUIDE.md](ADVERSARIAL_ALIGNMENT_GUIDE.md) - Unsupervised alignment

5. **For Developers**: Read [CLAUDE.md](CLAUDE.md)

## Getting Help

- **Documentation**: Check all .md files in the repository
- **Issues**: [GitHub Issues](https://github.com/bhaashik/BhaashikEmbedAlign/issues)
- **Discussions**: [GitHub Discussions](https://github.com/bhaashik/BhaashikEmbedAlign/discussions)

## Summary Checklist

- [ ] Conda/Miniconda installed (or virtualenv created)
- [ ] Repository cloned
- [ ] Environment created from `environment.yml` (or packages installed via pip)
- [ ] Environment activated
- [ ] `setup_project.py --all` executed successfully
- [ ] Installation verified with `setup_project.py --verify`
- [ ] Tests pass with `pytest`
- [ ] Example runs successfully with `python examples/basic_usage.py`

**All done?** You're ready to use BilingualEmbeddings! 🎉

---

**Questions?** Open an issue or start a discussion on GitHub.
