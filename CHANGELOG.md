# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2025-10-18

### Added

#### Core Framework
- **BilingualEmbedding class**: Main class for managing bilingual embeddings
  - Load and save embeddings
  - Compute cross-lingual similarities
  - Find nearest neighbors across languages
  - Support for multiple language pairs

- **Vocabulary class**: Vocabulary management system
  - Build vocabulary from corpus
  - Word-index mappings
  - Frequency tracking
  - Save/load functionality

#### Alignment Module
- **WordAligner class**: Word alignment for parallel corpora
  - Statistical alignment (IBM Model-like)
  - Sentence pair alignment
  - Alignment score computation
  - Save/load alignment models

#### Models Module
- **EmbeddingModel class**: Embedding training
  - Skip-gram training
  - CBOW training
  - Projection-based cross-lingual mapping
  - Monolingual embedding support

#### Data Management
- **ParallelCorpus class**: Parallel corpus management
  - Load from files
  - Iterate over sentence pairs
  - Corpus statistics
  - Support for bilingual data

- **MonolingualCorpus class**: Monolingual corpus management
  - Load from files
  - Vocabulary extraction
  - Corpus statistics

#### Utilities
- **I/O utilities**: File operations
  - Load/save embeddings (binary and text formats)
  - Dictionary management
  - Parallel corpus loading

- **Text utilities**: Text processing
  - Tokenization (multiple methods)
  - Text preprocessing
  - Unicode normalization
  - N-gram generation
  - Train/test splitting

#### Evaluation
- **EmbeddingEvaluator class**: Comprehensive evaluation
  - Dictionary induction (P@k)
  - Word similarity evaluation
  - Cross-lingual similarity
  - Nearest neighbor analysis
  - Multiple metrics support

#### Documentation
- Comprehensive README with quick start guide
- Architecture overview (ARCHITECTURE.md)
- Complete API reference (API.md)
- Detailed user guide (USER_GUIDE.md)
- Example documentation (EXAMPLES.md)
- Contributing guidelines (CONTRIBUTING.md)

#### Examples
- `basic_usage.py`: Getting started example
- `word_alignment.py`: Word alignment demonstration
- `training_embeddings.py`: Training workflow example
- `evaluation.py`: Evaluation metrics example

#### Testing
- Unit test infrastructure with pytest
- Test cases for core functionality
- Example verification

#### Project Structure
- Modular package organization
- Object-oriented design
- Type hints throughout
- Comprehensive docstrings
- setup.py for installation
- requirements.txt for dependencies
- .gitignore for version control

### Design Principles
- **Modularity**: Clear separation of concerns
- **Extensibility**: Easy to add new features
- **Reusability**: Components work independently
- **Documentation**: Every module and function documented
- **Type Safety**: Full type annotations

## [Unreleased]

### Planned Features
- Neural embedding models (Transformer-based)
- More alignment algorithms (IBM Models 1-5, FastAlign)
- Pre-trained embeddings for common language pairs
- Web interface for experimentation
- Additional evaluation benchmarks
- Multilingual support (>2 languages)
- GPU acceleration
- Distributed training support

---

## Release Notes

### Version 0.1.0

This is the initial release of BilingualEmbeddings, providing a complete, modular framework for creating bilingual word embeddings. The framework is designed for:

- **Researchers**: Experimenting with different bilingual embedding approaches
- **Developers**: Building applications that need cross-lingual capabilities
- **Low-resource languages**: Especially suited for languages with limited resources

Key highlights:
- Clean, object-oriented architecture
- Comprehensive documentation
- Working examples
- Extensible design
- Well-tested codebase

We welcome contributions and feedback!

---

For questions, issues, or contributions, please visit:
https://github.com/bhaashik/BilingualEmbeddings
