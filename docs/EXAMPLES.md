# Examples

This document provides comprehensive examples for using BilingualEmbeddings.

## Table of Contents

1. [Basic Usage](#basic-usage)
2. [Word Alignment](#word-alignment)
3. [Training Embeddings](#training-embeddings)
4. [Evaluation](#evaluation)
5. [Complete Workflow](#complete-workflow)

## Basic Usage

### Creating and Using Bilingual Embeddings

See [examples/basic_usage.py](../examples/basic_usage.py) for a complete working example.

```python
from bilingual_embeddings import BilingualEmbedding
import numpy as np

# Initialize
embedding = BilingualEmbedding('en', 'hi', embedding_dim=300)

# Create sample vocabularies and embeddings
source_vocab = {'hello': 0, 'world': 1, 'good': 2}
target_vocab = {'नमस्ते': 0, 'दुनिया': 1, 'अच्छा': 2}

source_embeddings = np.random.randn(3, 300)
target_embeddings = np.random.randn(3, 300)

# Load embeddings
embedding.load_embeddings(
    source_embeddings, target_embeddings,
    source_vocab, target_vocab
)

# Query embeddings
similarity = embedding.compute_similarity('hello', 'नमस्ते')
print(f"Similarity: {similarity}")

# Find translations
translations = embedding.find_nearest_neighbors('hello', k=5)
for word, score in translations:
    print(f"{word}: {score:.4f}")
```

## Word Alignment

### Training an Alignment Model

See [examples/word_alignment.py](../examples/word_alignment.py) for a complete working example.

```python
from bilingual_embeddings.alignment import WordAligner
from bilingual_embeddings.data import ParallelCorpus

# Create corpus
corpus = ParallelCorpus('en', 'hi')
corpus.add_sentence_pair(
    ['hello', 'world'],
    ['नमस्ते', 'दुनिया']
)
corpus.add_sentence_pair(
    ['good', 'morning'],
    ['शुभ', 'प्रभात']
)

# Train aligner
aligner = WordAligner(alignment_method='statistical')
aligner.train_from_parallel_corpus(
    corpus.source_sentences,
    corpus.target_sentences,
    num_iterations=5
)

# Get alignment scores
score = aligner.get_alignment_score('hello', 'नमस्ते')
print(f"Alignment score: {score}")

# Align new sentence
alignments = aligner.align_sentence_pair(
    ['hello', 'friend'],
    ['नमस्ते', 'दोस्त']
)
print(f"Alignments: {alignments}")
```

## Training Embeddings

### Training Monolingual Embeddings

```python
from bilingual_embeddings.models import EmbeddingModel
from bilingual_embeddings.core import Vocabulary
from bilingual_embeddings.data import MonolingualCorpus

# Load corpus
corpus = MonolingualCorpus('en')
corpus.load_from_file('corpus.txt', max_sentences=10000)

# Build vocabulary
vocab = Vocabulary()
vocab.build_from_corpus(
    corpus.sentences,
    min_freq=5,
    max_vocab_size=50000
)

# Train embeddings
model = EmbeddingModel(
    embedding_dim=300,
    learning_rate=0.025,
    model_type='skipgram'
)

embeddings = model.train_monolingual(
    corpus=corpus.sentences,
    vocab=vocab.word_to_idx,
    epochs=5,
    window_size=5
)

print(f"Trained embeddings shape: {embeddings.shape}")
```

### Learning Cross-lingual Projection

```python
from bilingual_embeddings.models import EmbeddingModel
import numpy as np

# Assume we have pre-trained embeddings
source_embeddings = np.random.randn(1000, 300)
target_embeddings = np.random.randn(1000, 300)

# Known word pairs (indices)
word_pairs = [
    (0, 0), (1, 1), (2, 2), (3, 3), (4, 4),
    (10, 10), (11, 11), (12, 12)
]

# Train projection
model = EmbeddingModel()
projection_matrix = model.train_projection(
    source_embeddings,
    target_embeddings,
    word_pairs
)

# Project source embeddings to target space
projected_embeddings = model.project_embeddings(
    source_embeddings,
    projection_matrix
)

print(f"Projection matrix shape: {projection_matrix.shape}")
print(f"Projected embeddings shape: {projected_embeddings.shape}")
```

## Evaluation

### Dictionary Induction Evaluation

```python
from bilingual_embeddings.evaluation import EmbeddingEvaluator
import numpy as np

# Create test data
source_embeddings = np.random.randn(100, 300)
target_embeddings = np.random.randn(100, 300)

# Test dictionary
test_dict = {i: i for i in range(20)}  # 20 word pairs

# Evaluate
evaluator = EmbeddingEvaluator()
precision_at_1 = evaluator.evaluate_dictionary_induction(
    source_embeddings,
    target_embeddings,
    test_dict,
    k=1
)
precision_at_5 = evaluator.evaluate_dictionary_induction(
    source_embeddings,
    target_embeddings,
    test_dict,
    k=5
)

print(f"P@1: {precision_at_1:.4f}")
print(f"P@5: {precision_at_5:.4f}")
```

### Word Similarity Evaluation

```python
from bilingual_embeddings.evaluation import EmbeddingEvaluator
import numpy as np

evaluator = EmbeddingEvaluator()

# Embeddings and vocabulary
embeddings = np.random.randn(100, 300)
vocab = {f"word_{i}": i for i in range(100)}

# Similarity dataset
similarity_data = [
    ('word_0', 'word_1', 0.8),
    ('word_2', 'word_3', 0.6),
    ('word_4', 'word_5', 0.9),
]

correlation = evaluator.evaluate_word_similarity(
    embeddings,
    vocab,
    similarity_data
)

print(f"Spearman correlation: {correlation:.4f}")
```

### Comprehensive Evaluation

```python
from bilingual_embeddings.evaluation import EmbeddingEvaluator

evaluator = EmbeddingEvaluator()

# Dictionary induction
p_at_1 = evaluator.evaluate_dictionary_induction(
    source_embeddings, target_embeddings, test_dict, k=1
)

# Cross-lingual similarity
word_pairs = [(0, 0), (1, 1), (2, 2)]
similarity = evaluator.evaluate_cross_lingual_similarity(
    source_embeddings, target_embeddings, word_pairs
)

# Nearest neighbors
gold_translations = {'hello': 'नमस्ते', 'world': 'दुनिया'}
nn_results = evaluator.evaluate_nearest_neighbors(
    source_embeddings, target_embeddings,
    source_vocab, target_vocab,
    gold_translations, k=5
)

# Print all metrics
evaluator.print_metrics()
```

## Complete Workflow

### End-to-End Example

```python
from bilingual_embeddings import BilingualEmbedding, Vocabulary
from bilingual_embeddings.data import ParallelCorpus
from bilingual_embeddings.alignment import WordAligner
from bilingual_embeddings.models import EmbeddingModel
from bilingual_embeddings.evaluation import EmbeddingEvaluator

# 1. Load parallel corpus
print("Loading corpus...")
corpus = ParallelCorpus('en', 'hi')
corpus.load_from_files('english.txt', 'hindi.txt')
print(f"Loaded {len(corpus)} sentence pairs")

# 2. Build vocabularies
print("Building vocabularies...")
source_vocab = Vocabulary()
target_vocab = Vocabulary()
source_vocab.build_from_corpus(corpus.source_sentences, min_freq=5)
target_vocab.build_from_corpus(corpus.target_sentences, min_freq=5)
print(f"Source vocab: {len(source_vocab)} words")
print(f"Target vocab: {len(target_vocab)} words")

# 3. Train word alignment
print("Training alignment...")
aligner = WordAligner(alignment_method='statistical')
aligner.train_from_parallel_corpus(
    corpus.source_sentences,
    corpus.target_sentences,
    num_iterations=5
)
print("Alignment trained")

# 4. Train embeddings
print("Training embeddings...")
source_model = EmbeddingModel(embedding_dim=300, model_type='skipgram')
target_model = EmbeddingModel(embedding_dim=300, model_type='skipgram')

source_embeddings = source_model.train_monolingual(
    corpus.source_sentences,
    source_vocab.word_to_idx,
    epochs=5
)

target_embeddings = target_model.train_monolingual(
    corpus.target_sentences,
    target_vocab.word_to_idx,
    epochs=5
)
print("Embeddings trained")

# 5. Create bilingual embedding
print("Creating bilingual embedding...")
bilingual = BilingualEmbedding('en', 'hi', embedding_dim=300)
bilingual.load_embeddings(
    source_embeddings,
    target_embeddings,
    source_vocab.word_to_idx,
    target_vocab.word_to_idx
)
print("Bilingual embedding created")

# 6. Evaluate
print("Evaluating...")
evaluator = EmbeddingEvaluator()

# Create test dictionary from alignments
test_dict = {}
for i, (src_word, src_idx) in enumerate(list(source_vocab.word_to_idx.items())[:100]):
    # Find most likely translation
    neighbors = bilingual.find_nearest_neighbors(src_word, k=1)
    if neighbors:
        tgt_word = neighbors[0][0]
        tgt_idx = target_vocab.get_index(tgt_word)
        if tgt_idx is not None:
            test_dict[src_idx] = tgt_idx

precision = evaluator.evaluate_dictionary_induction(
    source_embeddings,
    target_embeddings,
    test_dict,
    k=1
)
print(f"P@1: {precision:.4f}")

# 7. Save results
print("Saving...")
bilingual.save('bilingual_embeddings.npz')
aligner.save('aligner.json')
source_vocab.save('source_vocab.json')
target_vocab.save('target_vocab.json')
print("Complete!")
```

### Using Saved Models

```python
from bilingual_embeddings import BilingualEmbedding, Vocabulary
from bilingual_embeddings.alignment import WordAligner

# Load everything
print("Loading saved models...")
bilingual = BilingualEmbedding.load('bilingual_embeddings.npz')
aligner = WordAligner.load('aligner.json')
source_vocab = Vocabulary.load('source_vocab.json')
target_vocab = Vocabulary.load('target_vocab.json')

# Use for translation
query_word = 'hello'
translations = bilingual.find_nearest_neighbors(query_word, k=5)

print(f"Translations for '{query_word}':")
for word, score in translations:
    print(f"  {word}: {score:.4f}")

# Get alignment score
score = aligner.get_alignment_score('hello', 'नमस्ते')
print(f"Alignment score: {score:.4f}")
```

## Advanced Examples

### Custom Text Processing Pipeline

```python
from bilingual_embeddings.utils import (
    tokenize, preprocess_text, normalize_text
)

def process_corpus(filepath, output_filepath):
    """Process a corpus file."""
    with open(filepath, 'r', encoding='utf-8') as f_in:
        with open(output_filepath, 'w', encoding='utf-8') as f_out:
            for line in f_in:
                # Normalize
                text = normalize_text(line)
                
                # Preprocess
                text = preprocess_text(
                    text,
                    lowercase=True,
                    remove_punctuation=True
                )
                
                # Tokenize
                tokens = tokenize(text, method='simple')
                
                # Write
                f_out.write(' '.join(tokens) + '\n')

# Use it
process_corpus('raw_corpus.txt', 'processed_corpus.txt')
```

### Batch Processing

```python
from bilingual_embeddings import BilingualEmbedding

# Load embedding
bilingual = BilingualEmbedding.load('embeddings.npz')

# Process batch of queries
queries = ['hello', 'world', 'good', 'morning']
results = {}

for query in queries:
    results[query] = bilingual.find_nearest_neighbors(query, k=3)

# Display results
for query, neighbors in results.items():
    print(f"\n{query}:")
    for word, score in neighbors:
        print(f"  {word}: {score:.4f}")
```

For more examples, check the [examples/](../examples/) directory in the repository.
