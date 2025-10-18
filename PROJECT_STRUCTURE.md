# BilingualEmbeddings - Project Structure

## Overview

BilingualEmbeddings is a comprehensive framework for creating bilingual word embeddings for less-resourced languages. The project supports multiple embedding models, alignment techniques, and provides extensive visualization and integration capabilities.

## Directory Structure

```
BilingualEmbeddings/
├── bilingual_embeddings/          # Main package
│   ├── __init__.py
│   ├── core/                      # Core functionality
│   │   ├── __init__.py
│   │   ├── base.py                # Base classes for embeddings and aligners
│   │   ├── config.py              # Configuration management
│   │   └── pipeline.py            # Main pipeline orchestration
│   │
│   ├── data/                      # Data loading and preprocessing
│   │   ├── __init__.py
│   │   ├── loaders.py             # Corpus loaders (parallel, comparable, monolingual)
│   │   └── preprocessors.py      # Text preprocessing and tokenization
│   │
│   ├── models/                    # Embedding models
│   │   ├── __init__.py
│   │   ├── word2vec.py            # Word2Vec implementation
│   │   ├── fasttext.py            # FastText implementation
│   │   ├── transformer.py         # Transformer-based embeddings
│   │   └── bilingual.py           # Bilingual mapping
│   │
│   ├── alignment/                 # Word alignment
│   │   ├── __init__.py
│   │   ├── aligners.py            # Statistical/Neural/Hybrid aligners
│   │   └── mapping.py             # Cross-lingual mapping (Linear/Orthogonal/NonLinear)
│   │
│   ├── dictionary/                # Dictionary generation
│   │   ├── __init__.py
│   │   ├── generator.py           # Bilingual dictionary generation
│   │   ├── wordnet.py             # WordNet data creation
│   │   └── evaluator.py           # Dictionary evaluation metrics
│   │
│   ├── visualization/             # Visualization tools
│   │   ├── __init__.py
│   │   ├── embeddings.py          # Embedding visualization (t-SNE, UMAP, PCA)
│   │   ├── alignments.py          # Alignment visualization
│   │   └── evaluation.py          # Evaluation metrics visualization
│   │
│   ├── interop/                   # External integrations
│   │   ├── __init__.py
│   │   ├── java_bridge.py         # Java interoperability (JPype)
│   │   └── django_api.py          # Django REST API integration
│   │
│   └── utils/                     # Utilities
│       ├── __init__.py
│       ├── io.py                  # I/O utilities
│       ├── metrics.py             # Evaluation metrics
│       └── logging.py             # Logging utilities
│
├── examples/                      # Example scripts
│   ├── __init__.py
│   ├── basic_usage.py             # Basic usage example
│   ├── advanced_usage.py          # Advanced features
│   ├── java_integration.py        # Java integration example
│   ├── django_setup.py            # Django setup example
│   └── create_sample_data.py      # Create sample data
│
├── tests/                         # Unit tests
│   ├── __init__.py
│   └── test_config.py             # Configuration tests
│
├── config.example.yaml            # Example configuration file
├── requirements.txt               # Python dependencies
├── requirements-dev.txt           # Development dependencies
├── setup.py                       # Package setup
├── pytest.ini                     # Pytest configuration
├── .gitignore                     # Git ignore rules
├── MANIFEST.in                    # Package manifest
├── CONTRIBUTING.md                # Contribution guidelines
└── README.md                      # Main documentation
```

## Key Components

### 1. Core Module (`bilingual_embeddings/core/`)

**Purpose**: Provides fundamental building blocks for the entire framework.

- **config.py**: YAML/JSON configuration management with hierarchical access
- **base.py**: Abstract base classes defining interfaces for embeddings, aligners, and mappers
- **pipeline.py**: Main orchestration class that ties all components together

### 2. Data Module (`bilingual_embeddings/data/`)

**Purpose**: Handle various types of linguistic data.

**Supported formats**:
- Parallel corpora (TSV, JSON, TMX, directory-based)
- Comparable corpora (document-level alignment)
- Monolingual corpora
- Word alignments (Pharaoh format)
- Bilingual dictionaries

**Features**:
- Multiple tokenizer support (whitespace, NLTK, spaCy, SentencePiece, HuggingFace)
- Text preprocessing (normalization, case folding, etc.)

### 3. Models Module (`bilingual_embeddings/models/`)

**Purpose**: Implement various embedding algorithms.

**Supported models**:
- **Word2Vec**: Skip-gram and CBOW via Gensim
- **FastText**: Subword-aware embeddings for OOV handling
- **Transformer**: BERT/mBERT-based contextual embeddings
- **BilingualMapper**: Cross-lingual mapping between embedding spaces

**Plugin architecture**: Easy to add new models by inheriting from `BaseEmbedding`

### 4. Alignment Module (`bilingual_embeddings/alignment/`)

**Purpose**: Align words and embeddings across languages.

**Aligners**:
- **Statistical**: IBM models, co-occurrence-based
- **Neural**: Attention-based (placeholder for extension)
- **Hybrid**: Combination of approaches

**Mapping methods**:
- **Linear**: Simple least-squares mapping
- **Orthogonal**: Procrustes analysis (preserves distances)
- **NonLinear**: Neural network-based mapping

### 5. Dictionary Module (`bilingual_embeddings/dictionary/`)

**Purpose**: Generate and evaluate bilingual dictionaries.

**Features**:
- Dictionary generation with CSLS (Cross-domain Similarity Local Scaling)
- WordNet-like structure creation
- Evaluation metrics (Precision@K, MRR, Coverage)

### 6. Visualization Module (`bilingual_embeddings/visualization/`)

**Purpose**: Visual analysis of embeddings and results.

**Capabilities**:
- 2D/3D embedding plots (t-SNE, UMAP, PCA)
- Word alignment visualization (matrix, bipartite graph)
- Evaluation metrics visualization
- Learning curves and precision curves

### 7. Interoperability Module (`bilingual_embeddings/interop/`)

**Purpose**: Integration with external systems.

**Java Bridge** (`java_bridge.py`):
- JPype-based JVM integration
- Call Java tokenizers/aligners
- Export/import embeddings in Java-compatible formats
- Bidirectional data flow

**Django API** (`django_api.py`):
- Generate REST API endpoints
- Export embeddings for web applications
- Template generation for Django apps
- Multiple export formats (JSON, Pickle, HDF5)

### 8. Utils Module (`bilingual_embeddings/utils/`)

**Purpose**: Common utilities and helpers.

- **io.py**: Save/load embeddings and dictionaries in multiple formats
- **metrics.py**: Evaluation metrics (cosine similarity, AER, etc.)
- **logging.py**: Structured logging and progress tracking

## Usage Patterns

### Basic Usage

```python
from bilingual_embeddings import Config, EmbeddingPipeline

config = Config()
config.set('data.parallel_corpus_path', './data/parallel.txt')

pipeline = EmbeddingPipeline(config)
results = pipeline.run()
```

### Advanced Usage

```python
# Load custom configuration
config = Config('config.yaml')

# Step-by-step execution
pipeline = EmbeddingPipeline(config)
pipeline.load_data()
pipeline.train_embeddings()
pipeline.align_embeddings()
dictionary = pipeline.generate_dictionary()
pipeline.visualize()
```

### Plugin New Models

```python
from bilingual_embeddings.core.base import BaseEmbedding

class CustomEmbedding(BaseEmbedding):
    def train(self, corpus):
        # Your implementation
        pass

    def get_vector(self, word):
        # Your implementation
        pass

    # Implement other required methods
```

## Integration Points

### Java Project Integration

The project can:
1. **Call Java code** from Python (tokenizers, aligners, etc.)
2. **Export embeddings** in Java-compatible formats
3. **Share data** bidirectionally with Java projects

Example: Bhaashik annotation tool can use Python embeddings

### Django Web Application

The project can:
1. **Generate Django app** structure automatically
2. **Provide REST API** for translation and similarity queries
3. **Export data** in web-friendly formats

API endpoints:
- `/api/embeddings/translate/` - Translate words
- `/api/embeddings/similar/` - Find similar words
- `/api/embeddings/vocabulary/` - Get vocabulary

## Extension Points

### Adding New Embedding Models

1. Create new file in `bilingual_embeddings/models/`
2. Inherit from `BaseEmbedding`
3. Implement required methods
4. Register in `models/__init__.py`

### Adding New Alignment Methods

1. Create new aligner in `bilingual_embeddings/alignment/aligners.py`
2. Inherit from `BaseAligner`
3. Implement train and align methods

### Adding New Visualization Methods

1. Add method to appropriate visualizer class
2. Support new dimensionality reduction techniques
3. Create new plot types

## Configuration

All aspects are configurable via YAML/JSON:
- Languages
- Data paths
- Model hyperparameters
- Alignment methods
- Dictionary generation parameters
- Visualization settings
- Integration options

See `config.example.yaml` for full options.

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=bilingual_embeddings --cov-report=html

# Run specific test
pytest tests/test_config.py -v
```

## Dependencies

**Core**: NumPy, SciPy, Gensim, Matplotlib, scikit-learn

**Optional**:
- Transformers + PyTorch (for transformer embeddings)
- NLTK/spaCy (for advanced tokenization)
- UMAP (for advanced visualization)
- JPype (for Java integration)
- Django REST Framework (for web API)

## Development Workflow

1. **Setup**: Create virtual environment and install dependencies
2. **Code**: Follow PEP 8, use type hints
3. **Test**: Write tests for new features
4. **Format**: Use Black and Flake8
5. **Document**: Update docstrings and examples
6. **Commit**: Make descriptive commits
7. **PR**: Submit pull request with description

## Performance Considerations

- **Large vocabularies**: Use FastText for better OOV handling
- **Memory**: Embeddings loaded on-demand where possible
- **Speed**: Parallel processing in data loading
- **Scalability**: Support for mini-batch processing

## Future Extensions

Potential areas for expansion:
- More alignment algorithms (fast_align, eflomal integration)
- Multilingual support (beyond bilingual)
- Active learning for dictionary induction
- Zero-shot cross-lingual transfer
- Integration with more NLP tools
- Web interface for exploration
