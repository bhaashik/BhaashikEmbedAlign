# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

BilingualEmbeddings is a comprehensive framework for creating bilingual word embeddings for less-resourced languages. The framework supports multiple embedding models (Word2Vec, FastText, Transformers), alignment techniques (statistical, neural, adversarial), language identification, corpus cleaning/repair, and integration with Java/Django systems.

## Development Environment Setup

### Recommended: Conda Environment (Fully Reproducible)

```bash
# Clone the repository
git clone https://github.com/bhaashik/BilingualEmbeddings.git
cd BilingualEmbeddings

# Create conda environment from file (includes all dependencies)
conda env create -f environment.yml

# Activate environment
conda activate BilingualEmbeddings

# Run automated setup (downloads models, creates directories, etc.)
python setup_project.py --all

# Verify installation
python setup_project.py --verify
```

### Alternative: pip + virtualenv

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e .

# Or install with specific features
pip install -e ".[langid]"        # Language identification
pip install -e ".[corpus-repair]" # Corpus repair (LaBSE, LASER)
pip install -e ".[transformers]"  # Transformer models
pip install -e ".[all]"           # All optional dependencies

# Install development dependencies
pip install -r requirements-dev.txt

# Run automated setup
python setup_project.py --all
```

### Automated Setup Script

The `setup_project.py` script handles:
- Downloading FastText language ID model
- Setting up GlotLID cache
- Downloading NLTK data
- Creating project directories
- Creating sample data
- Verifying installation

```bash
# Full setup
python setup_project.py --all

# Specific components
python setup_project.py --models --nltk --data

# Just verify
python setup_project.py --verify
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=bilingual_embeddings --cov-report=html

# Run specific test file
pytest tests/test_config.py -v

# Run specific test function
pytest tests/test_config.py::test_config_creation -v
```

## Code Quality

```bash
# Format code with Black
black bilingual_embeddings/

# Lint with flake8
flake8 bilingual_embeddings/

# Type checking
mypy bilingual_embeddings/
```

## Running Examples

```bash
# Create sample data first
python examples/create_sample_data.py

# Basic pipeline usage
python examples/basic_usage.py

# Advanced features
python examples/advanced_usage.py

# Corpus cleaning with language ID
python examples/corpus_cleaning.py

# Corpus repair for parallel corpora
python examples/repair_corpus.py

# Adversarial alignment (unsupervised)
python examples/adversarial_alignment.py

# Train custom language ID model
python examples/train_langid_model.py
```

## Architecture Overview

### Core Pipeline Flow

1. **Data Loading** (`bilingual_embeddings/data/`)
   - ParallelCorpusLoader: TSV, JSON, TMX formats
   - MonolingualCorpusLoader: Plain text, JSON
   - ComparableCorpusLoader: Document-level alignment

2. **Embedding Training** (`bilingual_embeddings/models/`)
   - Word2VecEmbedding: Skip-gram/CBOW via Gensim
   - FastTextEmbedding: Subword-aware for OOV handling
   - TransformerEmbedding: BERT/mBERT contextual embeddings

3. **Alignment** (`bilingual_embeddings/alignment/`)
   - StatisticalAligner: IBM models, co-occurrence-based
   - OrthogonalMapper: Procrustes analysis (preserves distances)
   - Adversarial alignment: MUSE-style unsupervised alignment (no dictionary needed)

4. **Dictionary Generation** (`bilingual_embeddings/dictionary/`)
   - DictionaryGenerator: With CSLS (Cross-domain Similarity Local Scaling)
   - WordNetCreator: Build WordNet-like structures
   - DictionaryEvaluator: Precision@K, MRR metrics

### Key Modules

**Language Identification** (`bilingual_embeddings/langid/`)
- Multi-backend support: GlotLID, langid, FastText, Lingua
- LanguageIdentifier: Detect language with confidence scores
- CorpusCleaner: Remove wrong-language, low-quality, duplicate texts
- CorpusAligner: Fix mixed-up parallel corpora

**Corpus Repair** (`bilingual_embeddings/corpus_repair/`)
- Detector: Detect corpus quality issues (orientation, delimiters, misalignments)
- Matcher: SOTA similarity models (LaBSE, LASER, sentence-transformers)
- Corrector: Fix heavily mixed-up corpora
- CorpusRepairPipeline: End-to-end repair workflow

**Adversarial Alignment** (`bilingual_embeddings/alignment/adversarial/`)
- AdversarialAligner: MUSE-style GAN training for unsupervised alignment
- Discriminator: Neural network to distinguish source/target embeddings
- ProcrustesRefiner: Iterative refinement after adversarial training
- CSLSMatcher: Cross-domain similarity local scaling for better retrieval

**Integration** (`bilingual_embeddings/interop/`)
- JavaBridge: JPype-based JVM integration for Java tools (e.g., Bhaashik)
- DjangoAPI: Generate REST API endpoints for web applications

## Configuration

All functionality is configured via YAML files. See `config.example.yaml` for full options.

Key configuration sections:
- `languages`: Source and target language codes
- `data`: Corpus paths and output directories
- `embedding`: Model type, dimensions, hyperparameters
- `alignment`: Alignment method and parameters
- `mapping`: Mapping method (linear, orthogonal, nonlinear, adversarial)
- `dictionary`: Top-K, CSLS settings
- `visualization`: t-SNE, UMAP, PCA settings

Example:
```python
from bilingual_embeddings import Config, EmbeddingPipeline

config = Config('config.yaml')
config.set('languages.source', 'en')
config.set('languages.target', 'hi')
config.set('embedding.model_type', 'fasttext')

pipeline = EmbeddingPipeline(config)
results = pipeline.run()
```

## Common Tasks

### Training Language ID Models

```bash
# Train custom FastText language ID model
python examples/train_langid_model.py --data-dir ./langid_data --output ./models/my_langid.bin

# Test the trained model
python test_langid_training.py
```

### Corpus Cleaning

```bash
# Clean corpus with language identification
python examples/clean_real_corpus.py \
    --input ./corpus/mixed.txt \
    --output ./corpus/cleaned.txt \
    --source-lang hi \
    --target-lang en \
    --backend glotlid
```

### Corpus Repair

```bash
# Repair mixed-up parallel corpus
python examples/repair_corpus.py \
    --source ./input/source.txt \
    --target ./input/target.txt \
    --output-dir ./output \
    --matcher labse
```

### Adversarial Alignment (No Dictionary Required)

```bash
# Requires PyTorch
pip install -e ".[transformers]"

# Run adversarial alignment
python examples/adversarial_alignment.py \
    --source-emb ./embeddings/en.vec \
    --target-emb ./embeddings/hi.vec \
    --output ./output/aligned
```

## Plugin Architecture

### Adding New Embedding Models

1. Create file in `bilingual_embeddings/models/`
2. Inherit from `BaseEmbedding` (defined in `bilingual_embeddings/core/base.py`)
3. Implement required methods: `train()`, `get_vector()`, `get_vocabulary()`, `save()`, `load()`
4. Register in `bilingual_embeddings/models/__init__.py`

### Adding New Alignment Methods

1. Create aligner in `bilingual_embeddings/alignment/aligners.py`
2. Inherit from `BaseAligner`
3. Implement `train()` and `align()` methods
4. Update pipeline to support new method

## Data Formats

**Parallel Corpus (TSV)**:
```
Source sentence 1\tTarget sentence 1
Source sentence 2\tTarget sentence 2
```

**Parallel Corpus (JSON)**:
```json
[
  {"source": "Hello world", "target": "नमस्ते दुनिया"},
  {"source": "Good morning", "target": "सुप्रभात"}
]
```

**Word Alignments (Pharaoh format)**:
```
0-0 1-1 2-2
0-1 1-0
```

**Dictionary (JSON)**:
```json
{
  "hello": ["नमस्ते", "हेलो"],
  "world": ["दुनिया", "संसार"]
}
```

## Integration with External Systems

### Java Integration (e.g., Bhaashik Annotation Tool)

```python
from bilingual_embeddings.interop import JavaBridge

bridge = JavaBridge(config.config)

# Export embeddings for Java
bridge.export_embeddings_to_java(
    embedding,
    './embeddings.txt',
    format='text'
)

# Call Java methods
with bridge:
    result = bridge.call_java_method('YourClass', 'yourMethod', args)
```

### Django REST API

```python
from bilingual_embeddings.interop import DjangoAPI

api = DjangoAPI(config.config)

# Generate Django app
api.generate_django_app('./django_embeddings_app')

# Export data for Django
api.export_embeddings(source_emb, target_emb, './app/data')
```

API endpoints generated:
- `GET /api/embeddings/translate/?word=hello&top_k=5`
- `GET /api/embeddings/similar/?word=machine&language=source`
- `POST /api/embeddings/batch-translate/`

## Important Implementation Details

### Adversarial Alignment

The adversarial alignment module implements MUSE (Multilingual Unsupervised and Supervised Embeddings):
- Uses GAN training: Discriminator vs. Mapping network
- Requires PyTorch
- Works without seed dictionaries
- Iterative Procrustes refinement for optimal alignment
- CSLS for better cross-domain retrieval

See `ADVERSARIAL_ALIGNMENT_GUIDE.md` for detailed documentation.

### Language Identification

Multi-backend system with automatic fallback:
1. GlotLID (recommended for production)
2. FastText (good balance)
3. langid (fast, no setup)
4. Lingua (high precision)

Custom model training supported via `bilingual_embeddings.langid.training`.

See `LANGID_GUIDE.md` and `LANGID_TRAINING_GUIDE.md` for details.

### Corpus Repair

Handles heavily corrupted parallel corpora:
- Detects orientation issues (reversed source/target)
- Fixes delimiter problems
- Repairs split/joined sentences
- Realigns using similarity matching (LaBSE, LASER, sentence-transformers)

See `CORPUS_REPAIR_GUIDE.md` for detailed documentation.

## WSL2 Environment

This codebase is developed on WSL2 Ubuntu with conda. The project path uses Windows paths mounted in WSL2:
```
/mnt/d/Dropbox/backup-and-keep/D-Drive-HP-x360-14-cd/projects/Bhaashik/BilingualEmbeddings
```

Python environment: Conda environment named `BilingualEmbeddings`

## Package Building and Distribution

### Build Wheel Package

```bash
# Install build tools
pip install build twine

# Build wheel and source distribution
python -m build

# Output in dist/:
# - bilingual_embeddings-2.0.0-py3-none-any.whl
# - bilingual_embeddings-2.0.0.tar.gz

# Test the wheel
pip install dist/bilingual_embeddings-2.0.0-py3-none-any.whl
```

### Configuration Files

The project uses modern Python packaging:
- `pyproject.toml`: Main package configuration (PEP 518/621)
- `setup.py`: Legacy setup (backwards compatibility)
- `environment.yml`: Conda environment specification
- `requirements.txt`: Minimal core dependencies
- `requirements-full.txt`: All dependencies with version pins
- `requirements-dev.txt`: Development dependencies
- `MANIFEST.in`: Package data inclusion rules

### Version Management

Version is defined in `pyproject.toml`:
```toml
[project]
version = "2.0.0"
```

Update version in `pyproject.toml` when releasing.

## Documentation

- `README.md`: Main documentation
- `INSTALLATION.md`: Complete installation guide
- `QUICKSTART.md`: Quick start guide
- `PROJECT_STRUCTURE.md`: Detailed architecture
- `ADVERSARIAL_ALIGNMENT_GUIDE.md`: Adversarial training guide
- `LANGID_GUIDE.md`: Language identification guide
- `LANGID_TRAINING_GUIDE.md`: Custom model training
- `CORPUS_REPAIR_GUIDE.md`: Corpus repair guide
- `CONTRIBUTING.md`: Contribution guidelines
- `config.example.yaml`: Configuration template
- `CLAUDE.md`: This file - Development guide
