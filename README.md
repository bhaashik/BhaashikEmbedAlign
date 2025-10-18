# BilingualEmbeddings

A comprehensive, modular framework for creating bilingual embeddings for relatively less resource languages using parallel corpus, word alignment, comparable corpus, monolingual corpora, and other resources.

## Features

- **Modular Architecture**: Clean separation of concerns with dedicated modules for different functionalities
- **Object-Oriented Design**: Well-structured classes following SOLID principles
- **Easy to Extend**: Plugin architecture allows easy addition of new algorithms and methods
- **Comprehensive Documentation**: Detailed documentation for all modules and classes
- **Type Hints**: Full type annotations for better code clarity and IDE support
- **Flexible Data Handling**: Support for parallel and monolingual corpora
- **Multiple Training Methods**: Support for various embedding training approaches
- **Evaluation Tools**: Built-in evaluation metrics for assessing embedding quality

## Use Cases

1. **Dictionary Generation**: Create bilingual dictionaries between language pairs
2. **WordNet Data Creation**: Generate WordNet-style semantic resources
3. **Cross-lingual Word Embeddings**: Train embeddings that work across languages
4. **Low-Resource Language Support**: Especially designed for languages with limited resources

## Installation

### From Source

```bash
git clone https://github.com/bhaashik/BilingualEmbeddings.git
cd BilingualEmbeddings
pip install -e .
```

### Using pip (once published)

```bash
pip install bilingual-embeddings
```

### Requirements

- Python >= 3.7
- NumPy >= 1.20.0
- SciPy >= 1.7.0

## Quick Start

### Basic Usage

```python
from bilingual_embeddings import BilingualEmbedding, Vocabulary
from bilingual_embeddings.alignment import WordAligner
from bilingual_embeddings.data import ParallelCorpus

# Initialize bilingual embedding
embedding = BilingualEmbedding(
    source_lang='en',
    target_lang='hi',
    embedding_dim=300
)

# Load parallel corpus
corpus = ParallelCorpus(source_lang='en', target_lang='hi')
corpus.load_from_files('data/en.txt', 'data/hi.txt')

# Train word alignment
aligner = WordAligner(alignment_method='statistical')
aligner.train_from_parallel_corpus(
    corpus.source_sentences,
    corpus.target_sentences,
    num_iterations=5
)

# Find translations
score = aligner.get_alignment_score('hello', 'नमस्ते')
print(f"Alignment score: {score}")
```

### Training Embeddings

```python
from bilingual_embeddings.models import EmbeddingModel
from bilingual_embeddings.core import Vocabulary

# Create vocabulary
vocab = Vocabulary()
vocab.build_from_corpus(corpus.source_sentences)

# Train embeddings
model = EmbeddingModel(embedding_dim=300, model_type='skipgram')
embeddings = model.train_monolingual(
    corpus=corpus.source_sentences,
    vocab=vocab.word_to_idx,
    epochs=5,
    window_size=5
)
```

### Evaluation

```python
from bilingual_embeddings.evaluation import EmbeddingEvaluator

# Initialize evaluator
evaluator = EmbeddingEvaluator()

# Evaluate using dictionary induction
precision = evaluator.evaluate_dictionary_induction(
    source_embeddings=source_embeddings,
    target_embeddings=target_embeddings,
    test_dict=test_dictionary,
    k=1
)

# Print all metrics
evaluator.print_metrics()
```

## Project Structure

```
BilingualEmbeddings/
├── bilingual_embeddings/         # Main package
│   ├── __init__.py              # Package initialization
│   ├── core/                    # Core functionality
│   │   ├── embeddings.py        # BilingualEmbedding class
│   │   └── vocabulary.py        # Vocabulary management
│   ├── alignment/               # Word alignment
│   │   └── aligner.py           # WordAligner class
│   ├── models/                  # Embedding models
│   │   └── embedding_model.py   # EmbeddingModel class
│   ├── data/                    # Data management
│   │   └── corpus.py            # Corpus classes
│   ├── utils/                   # Utility functions
│   │   ├── io_utils.py          # I/O operations
│   │   └── text_utils.py        # Text processing
│   └── evaluation/              # Evaluation tools
│       └── evaluator.py         # EmbeddingEvaluator class
├── examples/                    # Example scripts
├── tests/                       # Unit and integration tests
│   ├── unit/                    # Unit tests
│   └── integration/             # Integration tests
├── docs/                        # Documentation
├── setup.py                     # Package setup
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## Documentation

Detailed documentation is available in the `docs/` directory:

- [Architecture Overview](docs/ARCHITECTURE.md)
- [API Reference](docs/API.md)
- [User Guide](docs/USER_GUIDE.md)
- [Contributing Guide](docs/CONTRIBUTING.md)
- [Examples](docs/EXAMPLES.md)

## Examples

See the `examples/` directory for complete working examples:

- `basic_usage.py` - Basic usage of the framework
- `training_embeddings.py` - Training embeddings from scratch
- `word_alignment.py` - Performing word alignment
- `evaluation.py` - Evaluating embedding quality

## Development

### Running Tests

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# Run with coverage
pytest --cov=bilingual_embeddings
```

### Code Style

```bash
# Format code
black bilingual_embeddings/

# Check style
flake8 bilingual_embeddings/

# Type checking
mypy bilingual_embeddings/
```

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](docs/CONTRIBUTING.md) for guidelines.

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{bilingual_embeddings,
  title = {BilingualEmbeddings: A Framework for Creating Bilingual Embeddings},
  author = {Bhaashik Team},
  year = {2025},
  url = {https://github.com/bhaashik/BilingualEmbeddings}
}
```

## Acknowledgments

- Thanks to all contributors who help improve this framework
- Special thanks to the NLP research community for inspiration and resources

## Contact

For questions and support:
- Open an issue on GitHub
- Check the documentation at [docs/](docs/)

## Roadmap

- [ ] Add support for more alignment algorithms
- [ ] Implement neural embedding models
- [ ] Add pre-trained embeddings for common language pairs
- [ ] Create web interface for easy experimentation
- [ ] Add more evaluation benchmarks
- [ ] Support for multilingual (>2 languages) embeddings
