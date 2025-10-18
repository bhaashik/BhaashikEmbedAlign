# Architecture Overview

## Design Principles

The BilingualEmbeddings framework is built on the following principles:

1. **Modularity**: Each module has a single, well-defined responsibility
2. **Object-Oriented Design**: Classes represent clear abstractions with encapsulated behavior
3. **Extensibility**: Easy to add new algorithms and methods
4. **Reusability**: Components can be used independently or combined
5. **Type Safety**: Full type annotations for better code clarity

## Module Structure

### Core Module (`bilingual_embeddings/core/`)

The core module contains the fundamental classes for the framework:

#### BilingualEmbedding
- **Purpose**: Main class for managing bilingual embeddings
- **Responsibilities**:
  - Loading and saving embeddings
  - Computing cross-lingual similarities
  - Finding nearest neighbors across languages
- **Key Methods**:
  - `load_embeddings()`: Load pre-trained embeddings
  - `compute_similarity()`: Compute similarity between words
  - `find_nearest_neighbors()`: Find translations

#### Vocabulary
- **Purpose**: Manage word-to-index mappings
- **Responsibilities**:
  - Building vocabulary from corpus
  - Word-index conversions
  - Frequency tracking
- **Key Methods**:
  - `build_from_corpus()`: Build vocabulary from text
  - `get_index()`: Get word index
  - `save()`/`load()`: Persistence

### Alignment Module (`bilingual_embeddings/alignment/`)

Handles word alignment between parallel sentences:

#### WordAligner
- **Purpose**: Align words in parallel sentences
- **Responsibilities**:
  - Training alignment models
  - Computing alignment scores
  - Aligning sentence pairs
- **Algorithms**:
  - Statistical alignment (IBM Model-like)
  - Embedding-based alignment
  - Hybrid methods

### Models Module (`bilingual_embeddings/models/`)

Contains embedding training algorithms:

#### EmbeddingModel
- **Purpose**: Train embedding models
- **Responsibilities**:
  - Monolingual embedding training
  - Projection learning
  - Cross-lingual mapping
- **Methods**:
  - Skip-gram training
  - CBOW training
  - Projection-based methods

### Data Module (`bilingual_embeddings/data/`)

Manages corpus data:

#### ParallelCorpus
- **Purpose**: Handle parallel corpus data
- **Features**:
  - Load from files
  - Iterate over sentence pairs
  - Get statistics

#### MonolingualCorpus
- **Purpose**: Handle monolingual corpus data
- **Features**:
  - Load from files
  - Build vocabulary
  - Compute statistics

### Utils Module (`bilingual_embeddings/utils/`)

Provides utility functions:

#### io_utils
- File I/O operations
- Loading/saving embeddings
- Dictionary management

#### text_utils
- Text preprocessing
- Tokenization
- Normalization

### Evaluation Module (`bilingual_embeddings/evaluation/`)

Tools for evaluating embedding quality:

#### EmbeddingEvaluator
- **Purpose**: Evaluate bilingual embeddings
- **Metrics**:
  - Dictionary induction (P@k)
  - Word similarity
  - Cross-lingual similarity
  - Translation accuracy

## Data Flow

```
Input Data (Parallel Corpus)
        ↓
ParallelCorpus → Vocabulary
        ↓
WordAligner (alignment training)
        ↓
EmbeddingModel (embedding training)
        ↓
BilingualEmbedding (cross-lingual space)
        ↓
EmbeddingEvaluator (evaluation)
        ↓
Results/Translations
```

## Class Relationships

```
BilingualEmbedding
    ├── uses → Vocabulary
    └── evaluated by → EmbeddingEvaluator

WordAligner
    └── trained on → ParallelCorpus

EmbeddingModel
    ├── trained on → MonolingualCorpus
    └── uses → Vocabulary

ParallelCorpus
    ├── contains → MonolingualCorpus (source)
    └── contains → MonolingualCorpus (target)
```

## Extension Points

### Adding New Alignment Methods

1. Subclass `WordAligner` or add new method to existing class
2. Implement alignment algorithm
3. Update `align_sentence_pair()` to use new method

```python
class CustomAligner(WordAligner):
    def __init__(self):
        super().__init__(alignment_method="custom")
    
    def _custom_alignment(self, source, target):
        # Implement your algorithm
        pass
```

### Adding New Embedding Models

1. Subclass `EmbeddingModel` or add new training method
2. Implement training algorithm
3. Update model type selection

```python
class NeuralEmbeddingModel(EmbeddingModel):
    def train_neural(self, corpus, vocab, **kwargs):
        # Implement neural network training
        pass
```

### Adding New Evaluation Metrics

1. Add method to `EmbeddingEvaluator`
2. Implement metric computation
3. Store result in `self.metrics`

```python
def evaluate_custom_metric(self, embeddings, **kwargs):
    # Compute metric
    score = compute_score(embeddings)
    self.metrics['custom_metric'] = score
    return score
```

## Design Patterns Used

1. **Factory Pattern**: For creating different types of models and aligners
2. **Strategy Pattern**: For selecting different algorithms (alignment, training)
3. **Template Method**: Base classes provide structure, subclasses implement details
4. **Singleton**: Configuration management (if needed)

## Error Handling

- Input validation at method entry points
- Descriptive error messages
- Logging for debugging
- Graceful degradation when possible

## Logging

All modules use Python's logging framework:

```python
import logging
logger = logging.getLogger(__name__)

logger.info("Starting training...")
logger.debug("Detailed debug information")
logger.warning("Something might be wrong")
logger.error("Error occurred")
```

## Performance Considerations

1. **NumPy Operations**: Use vectorized operations for efficiency
2. **Memory Management**: Stream large corpora when possible
3. **Caching**: Cache frequently accessed data
4. **Parallelization**: Support for parallel processing (future)

## Testing Strategy

1. **Unit Tests**: Test individual classes and methods
2. **Integration Tests**: Test module interactions
3. **End-to-End Tests**: Test complete workflows
4. **Performance Tests**: Benchmark critical operations

## Future Architecture Improvements

1. **Plugin System**: Dynamic loading of custom algorithms
2. **Configuration Management**: YAML/JSON config files
3. **Pipeline System**: Chain operations declaratively
4. **Distributed Training**: Support for distributed computing
5. **Web API**: REST API for remote usage
