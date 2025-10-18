# Usage Guide

## Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Install the package:**
   ```bash
   pip install -e .
   ```

## Training Bilingual Embeddings

### Method 1: From Parallel Corpus

```bash
bilingual-embeddings train-embeddings \
    --source-corpus data/en.txt \
    --target-corpus data/es.txt \
    --source-lang en \
    --target-lang es \
    --method parallel \
    --dim 300 \
    --window 5 \
    --min-count 5 \
    --epochs 10 \
    --output models/en-es.embeddings
```

### Method 2: From Monolingual Corpora

```bash
bilingual-embeddings train-embeddings \
    --source-corpus data/en_mono.txt \
    --target-corpus data/es_mono.txt \
    --source-lang en \
    --target-lang es \
    --method monolingual \
    --seed-dict data/en-es-seed.tsv \
    --dim 300 \
    --output models/en-es-mono.embeddings
```

## Word Alignment

```bash
bilingual-embeddings train-alignment \
    --source-corpus data/en.txt \
    --target-corpus data/es.txt \
    --method statistical \
    --iterations 5 \
    --output models/en-es.alignment
```

## Dictionary Generation

### From Alignment

```bash
bilingual-embeddings generate-dictionary \
    --method alignment \
    --alignment-model models/en-es.alignment \
    --min-confidence 0.1 \
    --top-k 5 \
    --format tsv \
    --output dictionaries/en-es.tsv
```

### From Embeddings

```bash
bilingual-embeddings generate-dictionary \
    --method embedding \
    --embedding-model models/en-es.embeddings \
    --min-similarity 0.3 \
    --top-k 5 \
    --format json \
    --output dictionaries/en-es.json
```

### Combined Method

```bash
bilingual-embeddings generate-dictionary \
    --method combined \
    --alignment-model models/en-es.alignment \
    --embedding-model models/en-es.embeddings \
    --alignment-weight 0.5 \
    --top-k 5 \
    --output dictionaries/en-es-combined.tsv
```

## WordNet Creation

### From Embeddings

```bash
bilingual-embeddings create-wordnet \
    --language es \
    --method embeddings \
    --embedding-model models/en-es.embeddings \
    --similarity-threshold 0.7 \
    --min-cluster-size 2 \
    --output wordnets/es.wordnet \
    --export-dir wordnets/es_export/
```

### Transfer from Source WordNet

```bash
bilingual-embeddings create-wordnet \
    --language es \
    --method transfer \
    --source-wordnet data/en_wordnet.json \
    --dictionary dictionaries/en-es.tsv \
    --min-confidence 0.5 \
    --output wordnets/es-transferred.wordnet \
    --export-dir wordnets/es_transfer_export/
```

## Python API Examples

### Example 1: Train and Use Embeddings

```python
from bilingual_embeddings import BilingualEmbedding
from bilingual_embeddings.corpus import ParallelCorpusReader

# Read parallel corpus
reader = ParallelCorpusReader("data/en.txt", "data/es.txt")
sentences = reader.read_sentences()

# Train embeddings
embedding = BilingualEmbedding(
    source_lang="en",
    target_lang="es",
    embedding_dim=300,
    method="parallel"
)

embedding.train_from_parallel_corpus(
    parallel_sentences=sentences,
    window=5,
    min_count=5,
    epochs=10
)

# Get similar words
neighbors = embedding.get_nearest_neighbors(
    word="cat",
    language="source",
    k=5
)
print(f"Similar words to 'cat': {neighbors}")

# Get cross-lingual neighbors
cross_neighbors = embedding.get_nearest_neighbors(
    word="cat",
    language="source",
    k=5,
    cross_lingual=True
)
print(f"Spanish translations of 'cat': {cross_neighbors}")

# Save embeddings
embedding.save("models/en-es.embeddings")
```

### Example 2: Word Alignment

```python
from bilingual_embeddings import WordAligner
from bilingual_embeddings.corpus import ParallelCorpusReader

# Read corpus
reader = ParallelCorpusReader("data/en.txt", "data/es.txt")
sentences = reader.read_sentences()

# Train aligner
aligner = WordAligner(method="statistical")
aligner.train_statistical(sentences, iterations=5)

# Align a sentence pair
alignments = aligner.align_sentence_pair(
    "the cat sits on the mat",
    "el gato se sienta en la alfombra",
    threshold=0.1
)
print(f"Alignments: {alignments}")

# Get best translations
translations = aligner.get_best_translations("cat", k=5)
print(f"Translations of 'cat': {translations}")

# Save aligner
aligner.save("models/en-es.alignment")
```

### Example 3: Dictionary Generation

```python
from bilingual_embeddings import WordAligner, DictionaryGenerator
from bilingual_embeddings.corpus import ParallelCorpusReader

# Train aligner
reader = ParallelCorpusReader("data/en.txt", "data/es.txt")
sentences = reader.read_sentences()

aligner = WordAligner(method="statistical")
aligner.train_statistical(sentences, iterations=5)

# Generate dictionary
generator = DictionaryGenerator(method="alignment")
generator.generate_from_alignment(
    aligner=aligner,
    min_confidence=0.1,
    top_k=5
)

# Look up translations
for word in ["cat", "dog", "book"]:
    translations = generator.get_translations(word)
    print(f"{word}: {translations}")

# Save dictionary
generator.save_to_file("dictionaries/en-es.tsv", format="tsv")
```

### Example 4: WordNet Creation

```python
from bilingual_embeddings import BilingualEmbedding, WordNetCreator

# Load embeddings
embedding = BilingualEmbedding.load("models/en-es.embeddings")

# Create WordNet
creator = WordNetCreator(language="es")
creator.create_from_embeddings(
    embeddings=embedding.target_embeddings,
    similarity_threshold=0.7,
    min_cluster_size=2,
    max_cluster_size=10
)

# Query WordNet
synonyms = creator.get_synonyms("gato")
print(f"Synonyms of 'gato': {synonyms}")

hypernyms = creator.get_hypernyms("gato")
print(f"Hypernyms of 'gato': {hypernyms}")

# Save WordNet
creator.save("wordnets/es.wordnet")
creator.export_to_wordnet_format("wordnets/es_export/")
```

## Best Practices

1. **Data Preparation:**
   - Clean and tokenize your corpus
   - Remove very short or very long sentences
   - Ensure proper encoding (UTF-8)

2. **Parameter Tuning:**
   - Start with default parameters
   - Increase embedding dimension for larger vocabularies
   - Adjust window size based on language properties
   - Use more epochs for smaller corpora

3. **Resource Management:**
   - Use `max_lines` parameter for testing on subsets
   - Consider memory usage with large corpora
   - Save intermediate results regularly

4. **Evaluation:**
   - Use held-out test sets for evaluation
   - Compare against existing dictionaries
   - Validate WordNet quality manually

## Troubleshooting

### Low Dictionary Quality

- Increase training iterations
- Use larger parallel corpus
- Combine multiple methods
- Adjust confidence thresholds

### Memory Issues

- Process corpus in batches
- Reduce embedding dimension
- Use `max_lines` parameter
- Enable streaming with `iter_sentences()`

### Poor Alignment

- Ensure proper sentence alignment
- Check data preprocessing
- Increase EM iterations
- Verify vocabulary overlap

## Additional Resources

- See `examples/` directory for more examples
- Check `tests/` for usage patterns
- Read source code documentation
