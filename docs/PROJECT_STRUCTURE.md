# Project Structure

This document provides a detailed overview of the BilingualEmbeddings project structure.

```
BilingualEmbeddings/
│
├── README.md                          # Project overview and quick start
├── CHANGELOG.md                       # Version history and changes
├── LICENSE                            # Apache License 2.0
├── setup.py                           # Package installation configuration
├── requirements.txt                   # Python dependencies
├── .gitignore                        # Git ignore patterns
│
├── bilingual_embeddings/             # Main package directory
│   ├── __init__.py                   # Package initialization and exports
│   │
│   ├── core/                         # Core functionality
│   │   ├── __init__.py
│   │   ├── embeddings.py             # BilingualEmbedding class
│   │   └── vocabulary.py             # Vocabulary management
│   │
│   ├── alignment/                    # Word alignment module
│   │   ├── __init__.py
│   │   └── aligner.py                # WordAligner class
│   │
│   ├── models/                       # Embedding training models
│   │   ├── __init__.py
│   │   └── embedding_model.py        # EmbeddingModel class
│   │
│   ├── data/                         # Data management
│   │   ├── __init__.py
│   │   └── corpus.py                 # Corpus classes
│   │
│   ├── utils/                        # Utility functions
│   │   ├── __init__.py
│   │   ├── io_utils.py               # I/O operations
│   │   └── text_utils.py             # Text processing
│   │
│   └── evaluation/                   # Evaluation tools
│       ├── __init__.py
│       └── evaluator.py              # EmbeddingEvaluator class
│
├── docs/                             # Documentation
│   ├── ARCHITECTURE.md               # Architecture and design patterns
│   ├── API.md                        # API reference (to be generated)
│   ├── USER_GUIDE.md                 # Comprehensive user guide
│   ├── EXAMPLES.md                   # Example documentation
│   └── CONTRIBUTING.md               # Contribution guidelines
│
├── examples/                         # Example scripts
│   ├── README.md                     # Examples overview
│   ├── basic_usage.py                # Basic operations example
│   ├── word_alignment.py             # Word alignment example
│   ├── training_embeddings.py        # Training workflow example
│   └── evaluation.py                 # Evaluation example
│
└── tests/                            # Test suite
    ├── __init__.py
    ├── unit/                         # Unit tests
    │   ├── __init__.py
    │   └── test_embeddings.py        # BilingualEmbedding tests
    └── integration/                  # Integration tests
        └── __init__.py
```

## Module Descriptions

### Core Package (`bilingual_embeddings/`)

The main package containing all functionality.

#### Core Module (`core/`)
- **embeddings.py**: Main `BilingualEmbedding` class for managing bilingual embeddings
- **vocabulary.py**: `Vocabulary` class for word-index mappings and frequency tracking

#### Alignment Module (`alignment/`)
- **aligner.py**: `WordAligner` class for aligning words in parallel sentences

#### Models Module (`models/`)
- **embedding_model.py**: `EmbeddingModel` class for training embeddings

#### Data Module (`data/`)
- **corpus.py**: `ParallelCorpus` and `MonolingualCorpus` classes for corpus management

#### Utils Module (`utils/`)
- **io_utils.py**: Functions for loading/saving embeddings, dictionaries, and corpora
- **text_utils.py**: Text preprocessing, tokenization, and normalization functions

#### Evaluation Module (`evaluation/`)
- **evaluator.py**: `EmbeddingEvaluator` class for assessing embedding quality

## Key Files

### Configuration Files

- **setup.py**: Package metadata and installation configuration
- **requirements.txt**: Python package dependencies
- **.gitignore**: Version control ignore patterns

### Documentation Files

- **README.md**: Project overview, features, installation, and quick start
- **CHANGELOG.md**: Version history and release notes
- **docs/ARCHITECTURE.md**: Design principles and architecture overview
- **docs/USER_GUIDE.md**: Detailed usage instructions
- **docs/EXAMPLES.md**: Example documentation and tutorials
- **docs/CONTRIBUTING.md**: Guidelines for contributing

### Example Scripts

All examples are self-contained and can be run independently:

1. **basic_usage.py**: Introduction to the framework
2. **word_alignment.py**: Word alignment demonstration
3. **training_embeddings.py**: Complete training workflow
4. **evaluation.py**: Comprehensive evaluation example

### Test Files

- **tests/unit/**: Unit tests for individual components
- **tests/integration/**: Integration tests (placeholder for future)

## Import Structure

```python
# Top-level imports
from bilingual_embeddings import (
    BilingualEmbedding,    # Main class
    Vocabulary,            # Vocabulary management
    WordAligner,           # Word alignment
    EmbeddingModel,        # Embedding training
)

# Module-specific imports
from bilingual_embeddings.data import ParallelCorpus, MonolingualCorpus
from bilingual_embeddings.evaluation import EmbeddingEvaluator
from bilingual_embeddings.utils import (
    load_parallel_corpus,
    save_embeddings,
    load_embeddings,
    tokenize,
    preprocess_text,
)
```

## Code Organization Principles

1. **Modularity**: Each module has a single, well-defined purpose
2. **Separation of Concerns**: Clear boundaries between components
3. **Dependency Direction**: High-level modules depend on low-level ones
4. **Encapsulation**: Internal implementation details are hidden
5. **Reusability**: Components can be used independently

## File Naming Conventions

- **Classes**: PascalCase (e.g., `BilingualEmbedding`, `WordAligner`)
- **Functions**: snake_case (e.g., `load_embeddings`, `tokenize`)
- **Files**: snake_case (e.g., `embedding_model.py`, `text_utils.py`)
- **Constants**: UPPER_SNAKE_CASE (if needed)

## Adding New Components

### Adding a New Module

1. Create directory: `bilingual_embeddings/new_module/`
2. Add `__init__.py` with exports
3. Implement functionality in separate files
4. Add to main `__init__.py` if needed
5. Write tests in `tests/unit/test_new_module.py`
6. Document in relevant docs files

### Adding a New Class

1. Create file in appropriate module
2. Implement class with docstrings
3. Add to module's `__init__.py`
4. Write unit tests
5. Add example usage
6. Update API documentation

### Adding a New Example

1. Create `examples/new_example.py`
2. Add docstring explaining purpose
3. Include step-by-step comments
4. Update `examples/README.md`
5. Test the example
6. Reference in main README.md

## Development Workflow

```bash
# 1. Clone repository
git clone https://github.com/bhaashik/BilingualEmbeddings.git
cd BilingualEmbeddings

# 2. Install in development mode
pip install -e ".[dev]"

# 3. Make changes
# ... edit files ...

# 4. Run tests
pytest tests/

# 5. Run examples
python examples/basic_usage.py

# 6. Format code
black bilingual_embeddings/

# 7. Check style
flake8 bilingual_embeddings/

# 8. Commit and push
git commit -m "Description of changes"
git push
```

## Documentation Standards

Every module, class, and function should have:
- Docstring describing purpose
- Parameters with types
- Return values with types
- Usage examples (when helpful)
- Notes on edge cases or limitations

## Testing Standards

Every component should have:
- Unit tests for core functionality
- Tests for edge cases
- Tests for error conditions
- Integration tests (when applicable)

## Questions?

- Check the [User Guide](docs/USER_GUIDE.md)
- Review the [Architecture](docs/ARCHITECTURE.md)
- See [Contributing Guidelines](docs/CONTRIBUTING.md)
- Open an issue on GitHub
