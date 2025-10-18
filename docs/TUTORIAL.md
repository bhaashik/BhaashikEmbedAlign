# Tutorial: Building Bilingual Embeddings for a Low-Resource Language Pair

This tutorial walks through creating bilingual embeddings for English-Hindi, a low-resource language pair.

## Prerequisites

- Python 3.7+
- Installed BilingualEmbeddings package
- Basic understanding of word embeddings

## Step 1: Prepare Your Data

### Parallel Corpus

Create two aligned text files:

**en.txt** (English):
```
the cat sits on the mat
the dog runs in the park
she reads a book every day
```

**hi.txt** (Hindi):
```
बिल्ली चटाई पर बैठी है
कुत्ता पार्क में दौड़ता है
वह हर दिन एक किताब पढ़ती है
```

## Step 2: Train Bilingual Embeddings

### Using Python API

```python
from bilingual_embeddings import BilingualEmbedding
from bilingual_embeddings.corpus import ParallelCorpusReader

# Read parallel corpus
reader = ParallelCorpusReader("en.txt", "hi.txt")
parallel_sentences = reader.read_sentences()

print(f"Loaded {len(parallel_sentences)} parallel sentences")

# Create embedding model
embedding = BilingualEmbedding(
    source_lang="en",
    target_lang="hi",
    embedding_dim=300,
    method="parallel"
)

# Train embeddings
print("Training embeddings...")
embedding.train_from_parallel_corpus(
    parallel_sentences=parallel_sentences,
    window=5,
    min_count=2,
    epochs=50
)

print("Training complete!")

# Save model
embedding.save("models/en-hi.embeddings")
print("Model saved to models/en-hi.embeddings")
```

### Using CLI

```bash
bilingual-embeddings train-embeddings \
    --source-corpus en.txt \
    --target-corpus hi.txt \
    --source-lang en \
    --target-lang hi \
    --method parallel \
    --dim 300 \
    --window 5 \
    --min-count 2 \
    --epochs 50 \
    --output models/en-hi.embeddings
```

## Step 3: Explore Word Similarities

```python
from bilingual_embeddings import BilingualEmbedding

# Load trained model
embedding = BilingualEmbedding.load("models/en-hi.embeddings")

# Find similar words in English
if "cat" in embedding.source_embeddings:
    similar_words = embedding.get_nearest_neighbors(
        word="cat",
        language="source",
        k=5
    )
    print(f"Words similar to 'cat': {similar_words}")

# Find Hindi translations
if "cat" in embedding.source_embeddings:
    translations = embedding.get_nearest_neighbors(
        word="cat",
        language="source",
        k=5,
        cross_lingual=True
    )
    print(f"Hindi translations of 'cat': {translations}")
```

## Step 4: Train Word Alignment

```python
from bilingual_embeddings import WordAligner

# Train alignment model
aligner = WordAligner(method="statistical")
aligner.train_statistical(
    parallel_sentences=parallel_sentences,
    iterations=10
)

# Align a sentence pair
alignments = aligner.align_sentence_pair(
    "the cat sits",
    "बिल्ली बैठी है",
    threshold=0.1
)

print(f"Alignments: {alignments}")

# Get translation probabilities
translations = aligner.get_best_translations("cat", k=5)
print(f"Translations of 'cat': {translations}")

# Save aligner
aligner.save("models/en-hi.alignment")
```

## Step 5: Generate Bilingual Dictionary

```python
from bilingual_embeddings import DictionaryGenerator

# Generate dictionary from alignment
generator = DictionaryGenerator(method="alignment")
generator.generate_from_alignment(
    aligner=aligner,
    min_confidence=0.1,
    top_k=5
)

# Look up words
words_to_translate = ["cat", "dog", "book", "read"]
for word in words_to_translate:
    translations = generator.get_translations(word, k=3)
    if translations:
        print(f"{word}:")
        for trans, score in translations:
            print(f"  → {trans} ({score:.4f})")

# Save dictionary
generator.save_to_file("dictionaries/en-hi.tsv", format="tsv")
```

### Using Embeddings for Dictionary

```python
# Generate dictionary from embeddings
generator_emb = DictionaryGenerator(method="embedding")
generator_emb.generate_from_embeddings(
    bilingual_embedding=embedding,
    top_k=5,
    min_similarity=0.3
)

# Compare with alignment-based
for word in ["cat", "dog"]:
    align_trans = generator.get_translations(word, k=3)
    emb_trans = generator_emb.get_translations(word, k=3)
    
    print(f"\n{word}:")
    print(f"  Alignment: {align_trans}")
    print(f"  Embeddings: {emb_trans}")
```

### Combined Method

```python
# Combine alignment and embeddings
generator_combined = DictionaryGenerator(method="combined")
generator_combined.generate_combined(
    aligner=aligner,
    bilingual_embedding=embedding,
    top_k=5,
    alignment_weight=0.6  # Weight alignment more
)

generator_combined.save_to_file("dictionaries/en-hi-combined.tsv")
```

## Step 6: Create WordNet for Hindi

```python
from bilingual_embeddings import WordNetCreator

# Create WordNet from Hindi embeddings
wordnet = WordNetCreator(language="hi")

# Method 1: From embeddings (clustering similar words)
wordnet.create_from_embeddings(
    embeddings=embedding.target_embeddings,
    similarity_threshold=0.75,
    min_cluster_size=2,
    max_cluster_size=8
)

print(f"Created {len(wordnet.synsets)} synsets")

# Query synonyms
for word in ["बिल्ली", "कुत्ता"]:
    if word in wordnet.word_to_synsets:
        synonyms = wordnet.get_synonyms(word)
        print(f"Synonyms of '{word}': {synonyms}")

# Save WordNet
wordnet.save("wordnets/hi.wordnet")
wordnet.export_to_wordnet_format("wordnets/hi_export/")
```

### Transfer from English WordNet

```python
# If you have an English WordNet
import json

# Example English WordNet (simplified)
en_wordnet = {
    "en_animal_001": {"cat", "feline"},
    "en_animal_002": {"dog", "canine"},
    "en_reading_001": {"read", "study"},
}

# Save it
with open("data/en_wordnet.json", "w") as f:
    json.dump({k: list(v) for k, v in en_wordnet.items()}, f)

# Transfer to Hindi
wordnet_transferred = WordNetCreator(language="hi")
wordnet_transferred.transfer_from_source_wordnet(
    source_wordnet=en_wordnet,
    dictionary=generator,
    min_confidence=0.3
)

print(f"Transferred {len(wordnet_transferred.synsets)} synsets")
wordnet_transferred.save("wordnets/hi-transferred.wordnet")
```

## Step 7: Evaluation

```python
# Evaluate dictionary quality
gold_dictionary = {
    "cat": {"बिल्ली"},
    "dog": {"कुत्ता"},
    "book": {"किताब"},
}

results = generator.evaluate(
    gold_dictionary=gold_dictionary,
    k_values=[1, 3, 5]
)

print("Dictionary Evaluation:")
for metric, value in results.items():
    print(f"  {metric}: {value:.4f}")
```

## Step 8: Use Cases

### Translation Candidates

```python
def get_translation_candidates(word, embedding, dictionary, k=3):
    """Get translation candidates from multiple sources."""
    
    candidates = {}
    
    # From dictionary
    dict_trans = dictionary.get_translations(word, k=k)
    for trans, score in dict_trans:
        candidates[trans] = candidates.get(trans, 0) + score
    
    # From embeddings
    if word in embedding.source_embeddings:
        emb_trans = embedding.get_nearest_neighbors(
            word, language="source", k=k, cross_lingual=True
        )
        for trans, score in emb_trans:
            candidates[trans] = candidates.get(trans, 0) + score
    
    # Sort by combined score
    sorted_candidates = sorted(
        candidates.items(),
        key=lambda x: x[1],
        reverse=True
    )
    
    return sorted_candidates[:k]

# Example usage
word = "cat"
candidates = get_translation_candidates(word, embedding, generator)
print(f"Best translations for '{word}':")
for trans, score in candidates:
    print(f"  {trans}: {score:.4f}")
```

### Finding Semantic Relations

```python
def find_related_words(word, embedding, wordnet, max_depth=2):
    """Find semantically related words."""
    
    related = {
        "similar": [],
        "synonyms": set(),
        "hypernyms": set(),
        "hyponyms": set()
    }
    
    # Similar words from embeddings
    if word in embedding.target_embeddings:
        related["similar"] = embedding.get_nearest_neighbors(
            word, language="target", k=5
        )
    
    # From WordNet
    if word in wordnet.word_to_synsets:
        related["synonyms"] = wordnet.get_synonyms(word)
        related["hypernyms"] = wordnet.get_hypernyms(word)
        related["hyponyms"] = wordnet.get_hyponyms(word)
    
    return related

# Example
hindi_word = "बिल्ली"
relations = find_related_words(hindi_word, embedding, wordnet)
print(f"Relations for '{hindi_word}':")
for rel_type, words in relations.items():
    print(f"  {rel_type}: {words}")
```

## Best Practices

1. **Data Quality**: Use clean, properly aligned parallel corpus
2. **Parameter Tuning**: Experiment with window size, epochs, and dimensions
3. **Evaluation**: Always evaluate on held-out test set
4. **Incremental Approach**: Start small, then scale up
5. **Combine Methods**: Use multiple approaches for better results

## Next Steps

- Scale up with larger corpora
- Fine-tune parameters for your specific language pair
- Integrate with downstream NLP tasks
- Contribute improvements back to the project!

## Troubleshooting

**Problem**: Poor quality translations
- **Solution**: Increase corpus size, adjust confidence thresholds

**Problem**: Out of memory
- **Solution**: Use smaller embedding dimension, process in batches

**Problem**: Slow training
- **Solution**: Reduce epochs, use smaller corpus for testing

## Additional Resources

- See `examples/` for more code samples
- Read `docs/API.md` for detailed API documentation
- Check `docs/USAGE.md` for CLI usage
