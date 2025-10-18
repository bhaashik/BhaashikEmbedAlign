# BilingualEmbeddings

A comprehensive toolkit for creating bilingual embeddings for relatively less-resourced languages. This project provides tools for processing parallel corpora, word alignment, dictionary generation, and WordNet data creation.

## Features

- **Bilingual Embeddings Training**: Create cross-lingual word embeddings using:
  - Parallel corpora
  - Monolingual corpora with seed dictionaries
  - Comparable corpora
  
- **Word Alignment**: Statistical word alignment using IBM Model 1-like approach

- **Dictionary Generation**: Automatic bilingual dictionary creation from:
  - Word alignments
  - Bilingual embeddings
  - Combined approaches

- **WordNet Creation**: Build semantic networks for less-resourced languages through:
  - Embedding-based synset creation
  - Transfer from source language WordNets
  - Semantic relation discovery

## Installation

```bash
# Clone the repository
git clone https://github.com/bhaashik/BilingualEmbeddings.git
cd BilingualEmbeddings

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

## Quick Start

### Python API

```python
from bilingual_embeddings import BilingualEmbedding, WordAligner, DictionaryGenerator

# Train bilingual embeddings from parallel corpus
parallel_sentences = [
    ("the cat sits on the mat", "el gato se sienta en la alfombra"),
    ("the dog runs in the park", "el perro corre en el parque"),
]

embedding = BilingualEmbedding(
    source_lang="en",
    target_lang="es",
    embedding_dim=300
)

embedding.train_from_parallel_corpus(
    parallel_sentences=parallel_sentences,
    epochs=10
)

# Train word alignment
aligner = WordAligner(method="statistical")
aligner.train_statistical(parallel_sentences, iterations=5)

# Generate dictionary
generator = DictionaryGenerator(method="alignment")
generator.generate_from_alignment(aligner, min_confidence=0.1)

# Get translations
translations = generator.get_translations("cat", k=5)
print(translations)
```

### Command Line Interface

Train embeddings:
```bash
bilingual-embeddings train-embeddings \
    --source-corpus data/en.txt \
    --target-corpus data/es.txt \
    --source-lang en \
    --target-lang es \
    --method parallel \
    --output models/en-es.embeddings
```

Train word alignment:
```bash
bilingual-embeddings train-alignment \
    --source-corpus data/en.txt \
    --target-corpus data/es.txt \
    --method statistical \
    --output models/en-es.alignment
```

Generate dictionary:
```bash
bilingual-embeddings generate-dictionary \
    --method alignment \
    --alignment-model models/en-es.alignment \
    --output dictionaries/en-es.tsv
```

Create WordNet:
```bash
bilingual-embeddings create-wordnet \
    --language es \
    --method embeddings \
    --embedding-model models/en-es.embeddings \
    --output wordnets/es.wordnet
```

## Usage Examples

See the `examples/` directory for detailed usage examples:

- `basic_usage.py`: Basic API usage examples
- More examples coming soon!

## Project Structure

```
BilingualEmbeddings/
├── src/bilingual_embeddings/
│   ├── __init__.py          # Package initialization
│   ├── embeddings.py        # Bilingual embedding models
│   ├── alignment.py         # Word alignment
│   ├── dictionary.py        # Dictionary generation
│   ├── wordnet.py          # WordNet creation
│   ├── corpus.py           # Corpus processing utilities
│   └── cli.py              # Command-line interface
├── examples/               # Usage examples
├── tests/                  # Unit tests
├── data/                   # Sample data (not included)
├── docs/                   # Documentation
├── requirements.txt        # Python dependencies
├── setup.py               # Package setup
└── README.md              # This file
```

## Core Components

### 1. BilingualEmbedding

Creates and manages bilingual word embeddings.

**Methods:**
- `train_from_parallel_corpus()`: Train from parallel sentences
- `train_from_monolingual()`: Train from separate monolingual corpora
- `get_nearest_neighbors()`: Find similar words (mono or cross-lingual)
- `save()` / `load()`: Persistence

### 2. WordAligner

Statistical word alignment for parallel text.

**Methods:**
- `train_statistical()`: Train IBM Model 1-like alignment
- `align_sentence_pair()`: Align a single sentence pair
- `align_corpus()`: Align entire corpus
- `get_best_translations()`: Get probable translations

### 3. DictionaryGenerator

Generate bilingual dictionaries from various sources.

**Methods:**
- `generate_from_alignment()`: Use word alignments
- `generate_from_embeddings()`: Use embedding similarities
- `generate_combined()`: Combine multiple signals
- `save_to_file()` / `load_from_file()`: I/O operations

### 4. WordNetCreator

Build semantic networks for less-resourced languages.

**Methods:**
- `create_from_embeddings()`: Cluster embeddings into synsets
- `transfer_from_source_wordnet()`: Transfer via translation
- `add_semantic_relations()`: Discover hypernym/hyponym relations
- `get_synonyms()`, `get_hypernyms()`, `get_hyponyms()`: Query relations

### 5. Corpus Readers

Utilities for reading various corpus formats:
- `ParallelCorpusReader`: Parallel text files
- `MonolingualCorpusReader`: Single language files
- `ComparableCorpusReader`: Comparable (non-parallel) corpora

## Data Requirements

The toolkit works with various types of data:

1. **Parallel Corpus**: Sentence-aligned bilingual text
   - Format: Two files with corresponding lines
   - Encoding: UTF-8
   - Preprocessing: Tokenized (recommended)

2. **Monolingual Corpora**: Single-language text
   - Format: One sentence per line
   - Used with seed dictionaries

3. **Seed Dictionary**: Initial word translations
   - Format: TSV (source\ttarget\tscore)
   - Used for mapping embedding spaces

4. **Comparable Corpus**: Similar-domain non-parallel text
   - Format: Two separate files
   - Used for domain-specific embeddings

## Research Applications

This toolkit is designed for:

- **Low-resource NLP**: Create resources for languages with limited data
- **Dictionary Induction**: Automatic bilingual dictionary creation
- **WordNet Construction**: Build semantic networks for new languages
- **Cross-lingual Transfer**: Transfer linguistic resources across languages
- **MT Evaluation**: Word alignment for machine translation research

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues.

## License

This project is licensed under the Apache License 2.0 - see the LICENSE file for details.

## Citation

If you use this toolkit in your research, please cite:

```bibtex
@software{bilingual_embeddings,
  title = {BilingualEmbeddings: A Toolkit for Low-Resource Language Embeddings},
  author = {Bhaashik},
  year = {2024},
  url = {https://github.com/bhaashik/BilingualEmbeddings}
}
```

## Acknowledgments

This project builds on research in:
- Cross-lingual word embeddings
- Statistical word alignment (IBM Models)
- WordNet construction and transfer
- Low-resource NLP

## Contact

For questions and feedback, please open an issue on GitHub.
