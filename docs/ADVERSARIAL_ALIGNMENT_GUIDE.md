# Adversarial Alignment for Bilingual Embeddings

A comprehensive guide to using adversarial training for unsupervised cross-lingual embedding alignment.

## Table of Contents

- [Overview](#overview)
- [Key Concepts](#key-concepts)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Configuration](#configuration)
- [Advanced Usage](#advanced-usage)
- [Evaluation](#evaluation)
- [Comparison with Other Methods](#comparison-with-other-methods)
- [Troubleshooting](#troubleshooting)
- [References](#references)

## Overview

The adversarial alignment module implements the MUSE (Multilingual Unsupervised and Supervised Embeddings) approach for aligning monolingual word embeddings across languages **without parallel data**.

### What Problem Does It Solve?

Traditional embedding alignment methods require:
- Bilingual dictionaries (seed dictionaries)
- Parallel corpora
- Manual supervision

Adversarial alignment enables:
- **Unsupervised alignment** with no bilingual dictionary
- **High-quality cross-lingual embeddings** for low-resource languages
- **Automatic dictionary generation** from aligned embeddings
- **Transfer learning** across languages

### When to Use Adversarial Alignment

**Use adversarial alignment when:**
- You have monolingual embeddings but no bilingual dictionary
- You want to avoid manual dictionary creation
- You need high-quality alignment for downstream tasks
- You're working with low-resource language pairs

**Use other methods when:**
- You have a good seed dictionary (use Procrustes directly)
- You have parallel data (use supervised methods)
- You need very fast alignment (adversarial training is slower)
- PyTorch is not available in your environment

## Key Concepts

### 1. Adversarial Training

The method uses a **Generative Adversarial Network (GAN)** approach:

- **Discriminator**: Neural network that tries to distinguish source embeddings from target embeddings
- **Mapping**: Linear transformation that tries to fool the discriminator by making mapped source embeddings look like target embeddings

**Training loop:**
```
for each epoch:
    for each batch:
        # Train discriminator
        discriminator.train(source_mapped, target)

        # Train mapping to fool discriminator
        mapping.train_to_fool(discriminator)
```

### 2. Procrustes Refinement

After adversarial training, the method applies **iterative Procrustes refinement**:

1. Build dictionary from current aligned embeddings
2. Apply orthogonal Procrustes to aligned pairs
3. Repeat until convergence

This refines the initial adversarial alignment to an optimal orthogonal mapping.

### 3. CSLS (Cross-domain Similarity Local Scaling)

CSLS addresses the **hubness problem** in high-dimensional spaces where some points become "hubs" that are nearest neighbors to many other points.

**Standard cosine similarity:**
```
similarity(x, y) = cos(x, y)
```

**CSLS similarity:**
```
CSLS(x, y) = 2 * cos(x, y) - mean_sim(x) - mean_sim(y)
```

where `mean_sim(x)` is the mean similarity of x to its k-nearest neighbors in the target space.

## Installation

### Basic Installation

```bash
# Install the package with adversarial support
pip install -e ".[transformers]"
```

### Dependencies

The adversarial alignment module requires:
- **PyTorch** (CPU or GPU)
- **NumPy**
- **SciPy**

```bash
# CPU version
pip install torch numpy scipy

# GPU version (CUDA 11.8)
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install numpy scipy
```

### Verification

Check if adversarial alignment is available:

```python
from bilingual_embeddings.alignment import ADVERSARIAL_AVAILABLE

if ADVERSARIAL_AVAILABLE:
    print("Adversarial alignment is available!")
else:
    print("PyTorch not found. Install with: pip install torch")
```

## Quick Start

### Example 1: Basic Adversarial Alignment

```python
import numpy as np
from bilingual_embeddings.alignment import AdversarialAligner, CSLSMatcher

# Load your monolingual embeddings
# (words, embeddings) = load_embeddings(...)
src_words = ['cat', 'dog', 'house', ...]  # English words
src_emb = np.array([...])  # [vocab_size, 300]

tgt_words = ['बिल्ली', 'कुत्ता', 'घर', ...]  # Hindi words
tgt_emb = np.array([...])  # [vocab_size, 300]

# Initialize aligner
aligner = AdversarialAligner(
    emb_dim=300,
    n_epochs=5,
    n_refinement=5,
    device='cpu'
)

# Train alignment (unsupervised!)
mapping, dictionary = aligner.train(
    src_emb=src_emb,
    tgt_emb=tgt_emb,
    src_words=src_words,
    tgt_words=tgt_words
)

# Use the aligned embeddings
src_aligned = np.dot(src_emb, mapping)

# Query the dictionary
print(f"Translation of 'cat': {dictionary.get('cat')}")
```

### Example 2: With Evaluation

```python
from bilingual_embeddings.alignment import AdversarialAligner, CSLSMatcher

# Load test lexicon (for evaluation)
# lexicon[src_idx] = {tgt_idx1, tgt_idx2, ...}
test_lexicon = load_test_lexicon('data/test_dict.txt')

# Create CSLS matcher
csls_matcher = CSLSMatcher(k=10)

# Define evaluator
def evaluator(src_emb, tgt_emb, mapping):
    src_aligned = np.dot(src_emb, mapping)
    accuracy = csls_matcher.compute_accuracy(
        src_aligned, tgt_emb, test_lexicon, lexicon_size=5000
    )
    return {'csls_accuracy': accuracy}

# Train with evaluation
aligner = AdversarialAligner(emb_dim=300, device='cuda')

mapping, dictionary = aligner.train(
    src_emb, tgt_emb, src_words, tgt_words,
    evaluator=evaluator,
    validation_metric='csls_accuracy'
)
```

### Example 3: Command-Line Usage

```bash
# Run the example script
python examples/adversarial_alignment.py \
    --src-emb data/cc.en.300.vec \
    --tgt-emb data/cc.hi.300.vec \
    --src-lang en \
    --tgt-lang hi \
    --output-dir output/en-hi \
    --n-epochs 5 \
    --n-refinement 5 \
    --device cuda
```

## Architecture

### Module Structure

```
bilingual_embeddings/alignment/adversarial/
├── __init__.py                    # Package exports
├── adversarial_aligner.py         # Main aligner class
├── discriminator.py               # Neural discriminator
├── procrustes_refiner.py          # Procrustes refinement
└── csls_matcher.py                # CSLS matching and evaluation
```

### Class Hierarchy

```
AdversarialAligner
├── Discriminator (neural network)
├── DiscriminatorTrainer (optimizer)
├── ProcrustesRefiner (iterative refinement)
└── CSLSMatcher (similarity scoring)
```

### Data Flow

```
Monolingual Embeddings (src, tgt)
           ↓
    [Adversarial Training]
    - Discriminator tries to distinguish src from tgt
    - Mapping tries to fool discriminator
           ↓
    Initial Alignment
           ↓
    [Procrustes Refinement]
    - Build dictionary from alignment
    - Apply orthogonal Procrustes
    - Repeat
           ↓
    Final Alignment + Dictionary
```

## Configuration

### AdversarialAligner Parameters

#### Training Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `emb_dim` | int | required | Embedding dimension |
| `n_epochs` | int | 5 | Number of adversarial training epochs |
| `epoch_size` | int | 1000000 | Batches per epoch |
| `batch_size` | int | 32 | Batch size for training |
| `dis_steps` | int | 5 | Discriminator steps per iteration |
| `device` | str | 'cpu' | Device ('cpu' or 'cuda') |

#### Optimizer Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `map_optimizer` | str | "sgd,lr=0.1" | Mapping optimizer config |
| `dis_optimizer` | str | "sgd,lr=0.1" | Discriminator optimizer config |
| `lr_decay` | float | 0.98 | Learning rate decay per epoch |
| `min_lr` | float | 1e-6 | Minimum learning rate |
| `lr_shrink` | float | 0.5 | LR shrink if validation decreases |

#### Discriminator Architecture

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dis_layers` | int | 2 | Number of hidden layers |
| `dis_hidden_dim` | int | 2048 | Hidden layer dimension |
| `dis_dropout` | float | 0.0 | Dropout rate |
| `dis_input_dropout` | float | 0.1 | Input dropout rate |
| `dis_smooth` | float | 0.1 | Label smoothing factor |
| `dis_clip_weights` | float | 0.0 | Weight clipping (0=disabled) |

#### Mapping Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `map_beta` | float | 0.001 | Orthogonality constraint weight |
| `map_id_init` | bool | True | Initialize as identity matrix |
| `dis_lambda` | float | 1.0 | Discriminator loss coefficient |
| `dis_most_frequent` | int | 75000 | Use top-k words for discrimination |

#### Refinement Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_refinement` | int | 5 | Procrustes refinement iterations |
| `dico_method` | str | 'csls_knn_10' | Dictionary method ('nn', 'csls_knn_10') |
| `dico_build` | str | 'S2T' | Build strategy ('S2T', 'T2S', 'S2T\|T2S', 'S2T&T2S') |
| `dico_threshold` | float | 0.0 | Confidence threshold |
| `dico_max_rank` | int | 15000 | Max word rank |

### Configuration Examples

#### Fast Training (Low Quality)

```python
aligner = AdversarialAligner(
    emb_dim=300,
    n_epochs=2,              # Fewer epochs
    epoch_size=100000,       # Smaller epochs
    n_refinement=2,          # Fewer refinement steps
    dis_hidden_dim=1024,     # Smaller discriminator
    device='cuda'
)
```

#### High Quality (Slow)

```python
aligner = AdversarialAligner(
    emb_dim=300,
    n_epochs=10,             # More epochs
    epoch_size=2000000,      # Larger epochs
    n_refinement=10,         # More refinement
    dis_hidden_dim=2048,     # Larger discriminator
    dis_layers=3,            # Deeper discriminator
    batch_size=64,           # Larger batches
    device='cuda'
)
```

#### CPU-Friendly

```python
aligner = AdversarialAligner(
    emb_dim=300,
    batch_size=16,           # Smaller batches
    dis_hidden_dim=1024,     # Smaller network
    device='cpu'
)
```

## Advanced Usage

### Custom Evaluation

```python
def custom_evaluator(src_emb, tgt_emb, mapping):
    """Custom evaluation function."""
    src_aligned = np.dot(src_emb, mapping)

    # Your custom metrics
    metrics = {}

    # Mean cosine similarity
    similarities = np.sum(src_aligned[:1000] * tgt_emb[:1000], axis=1)
    metrics['mean_cosine'] = float(np.mean(similarities))

    # CSLS accuracy on test set
    csls = CSLSMatcher(k=10)
    metrics['csls_acc'] = csls.compute_accuracy(
        src_aligned, tgt_emb, test_lexicon
    )

    # Precision@k
    for k in [1, 5, 10]:
        metrics[f'p@{k}'] = csls.compute_precision_at_k(
            src_aligned, tgt_emb, test_lexicon, k=k
        )

    return metrics

# Use custom evaluator
mapping, dictionary = aligner.train(
    src_emb, tgt_emb, src_words, tgt_words,
    evaluator=custom_evaluator,
    validation_metric='csls_acc'
)
```

### Using Procrustes Refiner Separately

```python
from bilingual_embeddings.alignment import ProcrustesRefiner, CSLSMatcher

# Load seed dictionary or use adversarial initialization
seed_dict = {'cat': 'बिल्ली', 'dog': 'कुत्ता', ...}

# Create refiner
refiner = ProcrustesRefiner(
    n_refinement=10,
    dico_method='csls_knn_10',
    dico_max_rank=20000
)

csls_matcher = CSLSMatcher(k=10)

# Refine alignment
final_mapping, final_dict, metrics_history = refiner.refine(
    src_emb=src_emb,
    tgt_emb=tgt_emb,
    src_words=src_words,
    tgt_words=tgt_words,
    initial_dictionary=seed_dict,
    csls_scorer=csls_matcher
)
```

### Using CSLS Matcher Separately

```python
from bilingual_embeddings.alignment import CSLSMatcher

# Create matcher
csls = CSLSMatcher(k=10, batch_size=1024)

# Get matches for source words
matches = csls.get_matches(src_emb, tgt_emb, src_to_tgt=True)

for i, (tgt_idx, score) in enumerate(matches[:10]):
    src_word = src_words[i]
    tgt_word = tgt_words[tgt_idx]
    print(f"{src_word} -> {tgt_word} (score: {score:.4f})")

# Compute CSLS scores for specific pairs
csls_scores = csls.compute_csls_scores(src_emb[:100], tgt_emb)
print(f"CSLS score matrix shape: {csls_scores.shape}")  # (100, tgt_vocab_size)
```

### Building Dictionaries with CSLS

```python
from bilingual_embeddings.alignment import CSLSMatcher
from bilingual_embeddings.alignment.adversarial.csls_matcher import CSLSDictionaryBuilder

csls_matcher = CSLSMatcher(k=10)

# Create dictionary builder
dict_builder = CSLSDictionaryBuilder(
    csls_matcher=csls_matcher,
    bidirectional=True,      # Use mutual nearest neighbors
    threshold=0.3,           # Minimum CSLS score
    max_rank=15000,          # Top 15k words
    max_size=10000           # Keep top 10k entries
)

# Build dictionary
dictionary = dict_builder.build(
    src_emb=src_aligned,     # Already aligned embeddings
    tgt_emb=tgt_emb,
    src_words=src_words,
    tgt_words=tgt_words
)

print(f"Dictionary size: {len(dictionary)}")
```

### Integration with Pipeline

```python
from bilingual_embeddings import Config, EmbeddingPipeline
from bilingual_embeddings.alignment import AdversarialAligner

# Configure pipeline
config = Config()
config.set('languages.source', 'en')
config.set('languages.target', 'hi')

# Use adversarial alignment
config.set('mapping.method', 'adversarial')
config.set('mapping.adversarial.n_epochs', 5)
config.set('mapping.adversarial.device', 'cuda')

# Run pipeline
pipeline = EmbeddingPipeline(config)
results = pipeline.run()
```

## Evaluation

### Metrics

#### 1. CSLS Accuracy

Percentage of source words whose nearest CSLS neighbor in target space is correct.

```python
csls_matcher = CSLSMatcher(k=10)
accuracy = csls_matcher.compute_accuracy(
    src_aligned, tgt_emb, test_lexicon, lexicon_size=5000
)
print(f"CSLS Accuracy: {accuracy:.4f}")
```

#### 2. Precision@k

Percentage of source words for which the correct translation appears in top-k.

```python
for k in [1, 5, 10]:
    precision = csls_matcher.compute_precision_at_k(
        src_aligned, tgt_emb, test_lexicon, k=k
    )
    print(f"Precision@{k}: {precision:.4f}")
```

#### 3. Mean Cosine Similarity

Average cosine similarity between aligned embedding pairs.

```python
src_aligned = np.dot(src_emb, mapping)
similarities = np.sum(src_aligned * tgt_emb, axis=1)
mean_cosine = np.mean(similarities)
print(f"Mean Cosine: {mean_cosine:.4f}")
```

### Creating Test Lexicons

```python
def load_test_lexicon(file_path, src_words, tgt_words):
    """
    Load test lexicon from file.

    File format (TSV):
    word1_src    word1_tgt
    word2_src    word2_tgt
    ...
    """
    src_w2i = {w: i for i, w in enumerate(src_words)}
    tgt_w2i = {w: i for i, w in enumerate(tgt_words)}

    lexicon = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            src_word, tgt_word = line.strip().split('\t')
            if src_word in src_w2i and tgt_word in tgt_w2i:
                src_idx = src_w2i[src_word]
                tgt_idx = tgt_w2i[tgt_word]

                if src_idx not in lexicon:
                    lexicon[src_idx] = set()
                lexicon[src_idx].add(tgt_idx)

    return lexicon
```

## Comparison with Other Methods

### Method Comparison Table

| Method | Supervision | Speed | Quality | Use Case |
|--------|-------------|-------|---------|----------|
| **Adversarial** | None | Slow | High | No dictionary available |
| **Procrustes** | Seed dict | Fast | High | Good seed dictionary |
| **Linear** | Parallel data | Fast | Medium | Parallel corpus available |
| **Neural** | Parallel data | Medium | High | Large parallel corpus |

### Performance Comparison

Typical results on standard benchmarks (en-es, en-fr):

| Method | P@1 | P@5 | P@10 |
|--------|-----|-----|------|
| Adversarial (MUSE) | 75-80% | 85-90% | 90-95% |
| Procrustes (supervised) | 80-85% | 90-95% | 95-98% |
| Baseline (no alignment) | 5-10% | 15-20% | 20-25% |

**Note**: Performance varies significantly by language pair and embedding quality.

### When to Use Each Method

**Adversarial:**
- ✅ No bilingual dictionary available
- ✅ High-quality monolingual embeddings
- ✅ Sufficient computational resources
- ❌ Very low-resource languages (< 10M tokens)
- ❌ Distant language pairs (may fail to converge)

**Procrustes:**
- ✅ Seed dictionary available (500-5000 pairs)
- ✅ Need fast alignment
- ✅ Known correspondences
- ❌ No dictionary at all

**Linear/Neural:**
- ✅ Parallel data available
- ✅ Task-specific alignment needed
- ❌ No parallel data

## Troubleshooting

### Common Issues

#### 1. Discriminator Converges Too Quickly

**Symptoms:**
- Discriminator loss goes to 0 very quickly
- Mapping doesn't improve
- Poor final accuracy

**Solutions:**
```python
aligner = AdversarialAligner(
    emb_dim=300,
    dis_smooth=0.2,          # Increase label smoothing
    dis_dropout=0.1,         # Add dropout
    map_optimizer="sgd,lr=0.05",  # Lower mapping LR
    dis_lambda=0.5           # Reduce discriminator weight
)
```

#### 2. Training Doesn't Converge

**Symptoms:**
- Loss oscillates
- No improvement over epochs
- Random-looking results

**Solutions:**
```python
aligner = AdversarialAligner(
    emb_dim=300,
    lr_decay=0.95,           # Faster LR decay
    batch_size=64,           # Larger batches
    dis_most_frequent=50000, # Use more words
    map_id_init=True         # Ensure identity init
)
```

#### 3. Out of Memory (GPU)

**Symptoms:**
- CUDA out of memory error
- Training crashes

**Solutions:**
```python
aligner = AdversarialAligner(
    emb_dim=300,
    batch_size=16,           # Smaller batches
    dis_hidden_dim=1024,     # Smaller discriminator
    dis_most_frequent=50000  # Use fewer words
)

# Or use CPU
aligner = AdversarialAligner(emb_dim=300, device='cpu')
```

#### 4. Poor Quality Dictionaries

**Symptoms:**
- Many incorrect translations
- Low precision

**Solutions:**
```python
# Increase dictionary quality constraints
refiner = ProcrustesRefiner(
    dico_threshold=0.3,      # Higher confidence threshold
    dico_max_rank=10000,     # Use only top words
    dico_method='csls_knn_10',  # Use CSLS
    n_refinement=10          # More refinement iterations
)
```

### Debugging Tips

#### Enable Verbose Logging

```python
import logging

logging.basicConfig(level=logging.DEBUG)

aligner = AdversarialAligner(emb_dim=300, verbose=2)
```

#### Monitor Training

```python
def monitoring_evaluator(src_emb, tgt_emb, mapping):
    """Evaluator with detailed logging."""
    src_aligned = np.dot(src_emb, mapping)

    # Check orthogonality
    W = mapping
    orth_error = np.linalg.norm(W.T @ W - np.eye(len(W)))

    # Check mean cosine
    sample = src_aligned[:1000]
    mean_cos = np.mean(np.sum(sample * tgt_emb[:1000], axis=1))

    print(f"Orthogonality error: {orth_error:.6f}")
    print(f"Mean cosine: {mean_cos:.4f}")

    return {'mean_cosine': mean_cos}
```

#### Validate Embeddings

```python
def validate_embeddings(emb, words):
    """Check embedding quality."""
    # Check for NaNs
    if np.isnan(emb).any():
        raise ValueError("Embeddings contain NaN values")

    # Check for zeros
    norms = np.linalg.norm(emb, axis=1)
    if (norms == 0).any():
        raise ValueError("Embeddings contain zero vectors")

    # Check vocabulary
    if len(words) != len(emb):
        raise ValueError("Word count doesn't match embedding count")

    print(f"✓ Embeddings validated: {len(words)} words, dim={emb.shape[1]}")
```

## References

### Papers

1. **MUSE (Multilingual Unsupervised and Supervised Embeddings)**
   - Conneau et al. (2018) "Word Translation Without Parallel Data"
   - https://arxiv.org/abs/1710.04087

2. **CSLS (Cross-domain Similarity Local Scaling)**
   - Conneau et al. (2018) - Same paper as above
   - Addresses hubness problem in cross-lingual retrieval

3. **Procrustes Analysis**
   - Schönemann (1966) "A generalized solution of the orthogonal Procrustes problem"
   - Optimal orthogonal alignment

### Code Repositories

1. **Facebook MUSE**
   - https://github.com/facebookresearch/MUSE
   - Original implementation

2. **VecMap**
   - https://github.com/artetxem/vecmap
   - Alternative implementation

### Related Documentation

- [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) - Framework architecture
- [QUICKSTART.md](QUICKSTART.md) - Getting started guide
- [README.md](README.md) - Main documentation

---

**Last Updated:** 2024
**Version:** 1.0.0
