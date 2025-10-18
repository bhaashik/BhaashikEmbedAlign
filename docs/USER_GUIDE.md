# User Guide

This guide provides comprehensive instructions for using the BilingualEmbeddings framework.

## Table of Contents

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Core Concepts](#core-concepts)
4. [Working with Corpora](#working-with-corpora)
5. [Training Embeddings](#training-embeddings)
6. [Word Alignment](#word-alignment)
7. [Evaluation](#evaluation)
8. [Advanced Usage](#advanced-usage)

## Installation

### Requirements

- Python 3.7 or higher
- NumPy 1.20.0 or higher
- SciPy 1.7.0 or higher

### Installing from Source

```bash
git clone https://github.com/bhaashik/BilingualEmbeddings.git
cd BilingualEmbeddings
pip install -e .
```

### Verifying Installation

```python
import bilingual_embeddings
print(bilingual_embeddings.__version__)
```

## Quick Start

### Basic Example

```python
from bilingual_embeddings import BilingualEmbedding
import numpy as np

# Create embedding
embedding = BilingualEmbedding('en', 'hi', embedding_dim=300)

# Load your embeddings
source_vocab = {'hello': 0, 'world': 1}
target_vocab = {'नमस्ते': 0, 'दुनिया': 1}
source_embeddings = np.random.randn(2, 300)
target_embeddings = np.random.randn(2, 300)

embedding.load_embeddings(
    source_embeddings, target_embeddings,
    source_vocab, target_vocab
)

# Find translations
neighbors = embedding.find_nearest_neighbors('hello', k=5)
print(neighbors)
```

## Core Concepts

### Bilingual Embeddings

Bilingual embeddings represent words from two languages in a shared vector space, where semantically similar words are close to each other, regardless of language.

### Vocabulary

The Vocabulary class manages word-to-index mappings for efficient lookup:

```python
from bilingual_embeddings import Vocabulary

vocab = Vocabulary()
vocab.add_word('hello')
vocab.add_word('world')

idx = vocab.get_index('hello')
word = vocab.get_word(idx)
```

### Corpus Management

The framework provides classes for managing both parallel and monolingual corpora:

```python
from bilingual_embeddings.data import ParallelCorpus, MonolingualCorpus

# Parallel corpus
parallel = ParallelCorpus('en', 'hi')
parallel.load_from_files('source.txt', 'target.txt')

# Monolingual corpus
mono = MonolingualCorpus('en')
mono.load_from_file('corpus.txt')
```

## Working with Corpora

### Loading Parallel Corpus

```python
from bilingual_embeddings.data import ParallelCorpus

corpus = ParallelCorpus('en', 'hi')
corpus.load_from_files(
    source_filepath='data/english.txt',
    target_filepath='data/hindi.txt',
    max_sentences=10000
)

# Get statistics
stats = corpus.get_statistics()
print(f"Loaded {stats['num_sentence_pairs']} sentence pairs")
```

### Creating Corpus Programmatically

```python
corpus = ParallelCorpus('en', 'hi')
corpus.add_sentence_pair(
    ['hello', 'world'],
    ['नमस्ते', 'दुनिया']
)
```

### Iterating Over Corpus

```python
for src_sent, tgt_sent in corpus:
    print(f"Source: {' '.join(src_sent)}")
    print(f"Target: {' '.join(tgt_sent)}")
```

## Training Embeddings

### Monolingual Embeddings

```python
from bilingual_embeddings.models import EmbeddingModel
from bilingual_embeddings.core import Vocabulary

# Build vocabulary
vocab = Vocabulary()
vocab.build_from_corpus(corpus.source_sentences, min_freq=5)

# Train embeddings
model = EmbeddingModel(
    embedding_dim=300,
    learning_rate=0.025,
    model_type='skipgram'
)

embeddings = model.train_monolingual(
    corpus=corpus.source_sentences,
    vocab=vocab.word_to_idx,
    epochs=5,
    window_size=5
)
```

### Projection-based Cross-lingual Embeddings

```python
# Train projection matrix
word_pairs = [(0, 0), (1, 1), (2, 2)]  # Aligned word indices

projection_matrix = model.train_projection(
    source_embeddings=source_embeddings,
    target_embeddings=target_embeddings,
    word_pairs=word_pairs
)

# Project embeddings
projected_embeddings = model.project_embeddings(
    source_embeddings,
    projection_matrix
)
```

## Word Alignment

### Training Alignment Model

```python
from bilingual_embeddings.alignment import WordAligner

aligner = WordAligner(alignment_method='statistical')
aligner.train_from_parallel_corpus(
    source_corpus=corpus.source_sentences,
    target_corpus=corpus.target_sentences,
    num_iterations=5
)
```

### Aligning Sentences

```python
source_sentence = ['hello', 'world']
target_sentence = ['नमस्ते', 'दुनिया']

alignments = aligner.align_sentence_pair(
    source_sentence,
    target_sentence
)

for src_idx, tgt_idx in alignments:
    print(f"{source_sentence[src_idx]} → {target_sentence[tgt_idx]}")
```

### Getting Alignment Scores

```python
score = aligner.get_alignment_score('hello', 'नमस्ते')
print(f"Alignment probability: {score:.4f}")
```

## Evaluation

### Dictionary Induction

```python
from bilingual_embeddings.evaluation import EmbeddingEvaluator

evaluator = EmbeddingEvaluator()

# Test dictionary: {source_idx: target_idx}
test_dict = {0: 0, 1: 1, 2: 2}

precision = evaluator.evaluate_dictionary_induction(
    source_embeddings=source_embeddings,
    target_embeddings=target_embeddings,
    test_dict=test_dict,
    k=1  # Precision@1
)

print(f"P@1: {precision:.4f}")
```

### Word Similarity

```python
# Similarity dataset: [(word1, word2, human_score), ...]
similarity_data = [
    ('hello', 'hi', 0.9),
    ('world', 'earth', 0.7),
]

correlation = evaluator.evaluate_word_similarity(
    embeddings=source_embeddings,
    vocab=source_vocab,
    similarity_dataset=similarity_data
)

print(f"Spearman correlation: {correlation:.4f}")
```

### Nearest Neighbor Evaluation

```python
gold_translations = {
    'hello': 'नमस्ते',
    'world': 'दुनिया',
}

results = evaluator.evaluate_nearest_neighbors(
    source_embeddings=source_embeddings,
    target_embeddings=target_embeddings,
    source_vocab=source_vocab,
    target_vocab=target_vocab,
    gold_translations=gold_translations,
    k=5
)

print(f"Precision: {results['precision']:.4f}")
print(f"Recall: {results['recall']:.4f}")
print(f"F1: {results['f1']:.4f}")
```

## Advanced Usage

### Saving and Loading

#### Embeddings

```python
# Save
embedding.save('embeddings.npz')

# Load
loaded_embedding = BilingualEmbedding.load('embeddings.npz')
```

#### Vocabulary

```python
# Save
vocab.save('vocabulary.json')

# Load
loaded_vocab = Vocabulary.load('vocabulary.json')
```

#### Alignment Model

```python
# Save
aligner.save('aligner.json')

# Load
loaded_aligner = WordAligner.load('aligner.json')
```

### Text Preprocessing

```python
from bilingual_embeddings.utils import preprocess_text, tokenize

# Preprocess text
text = "Hello, World! This is a test."
cleaned = preprocess_text(
    text,
    lowercase=True,
    remove_punctuation=True
)

# Tokenize
tokens = tokenize(cleaned, method='whitespace')
```

### Loading Embeddings from File

```python
from bilingual_embeddings.utils import load_embeddings, save_embeddings

# Load
embeddings, vocab = load_embeddings('embeddings.npz', binary=True)

# Save
save_embeddings(embeddings, vocab, 'output.npz', binary=True)
```

### Working with Bilingual Dictionaries

```python
from bilingual_embeddings.utils import load_dictionary, save_dictionary

# Load dictionary
dictionary = load_dictionary('dict.txt')

# Save dictionary
save_dictionary(dictionary, 'output_dict.txt')
```

### Custom Alignment Methods

You can extend the framework with custom alignment methods:

```python
class CustomAligner(WordAligner):
    def __init__(self):
        super().__init__(alignment_method='custom')
    
    def _custom_alignment(self, source, target):
        # Implement your alignment algorithm
        alignments = []
        # ... your code ...
        return alignments
```

### Custom Embedding Models

```python
class CustomEmbeddingModel(EmbeddingModel):
    def train_custom(self, corpus, **kwargs):
        # Implement your training algorithm
        pass
```

## Tips and Best Practices

1. **Start Small**: Test with a small corpus first
2. **Vocabulary Size**: Filter low-frequency words to reduce memory
3. **Dimension**: 300 dimensions is standard, but 100-200 works for small datasets
4. **Alignment**: More iterations generally improve alignment quality
5. **Evaluation**: Always evaluate on held-out test data

## Troubleshooting

### Out of Memory

- Reduce vocabulary size with `max_vocab_size` parameter
- Reduce embedding dimension
- Process data in batches

### Poor Alignment Quality

- Increase number of training iterations
- Ensure corpus is properly aligned
- Try different alignment methods

### Low Embedding Quality

- Increase training epochs
- Use larger corpus
- Tune hyperparameters (learning rate, window size)

## Getting Help

- Check the [API Reference](API.md)
- See [Examples](../examples/)
- Open an issue on GitHub
- Read the [Architecture Guide](ARCHITECTURE.md)
