# API Reference

## Core Classes

### BilingualEmbedding

Main class for creating and managing bilingual embeddings.

#### Constructor

```python
BilingualEmbedding(source_lang, target_lang, embedding_dim=300, method="parallel")
```

**Parameters:**
- `source_lang` (str): Source language code (e.g., 'en', 'hi')
- `target_lang` (str): Target language code
- `embedding_dim` (int): Dimension of embeddings (default: 300)
- `method` (str): Method to use ('parallel', 'comparable', 'monolingual')

#### Methods

##### train_from_parallel_corpus()

```python
train_from_parallel_corpus(parallel_sentences, window=5, min_count=5, epochs=10)
```

Train bilingual embeddings from parallel corpus.

**Parameters:**
- `parallel_sentences` (List[Tuple[str, str]]): List of (source_sentence, target_sentence) tuples
- `window` (int): Context window size
- `min_count` (int): Minimum word frequency
- `epochs` (int): Number of training epochs

**Returns:** self

##### train_from_monolingual()

```python
train_from_monolingual(source_sentences, target_sentences, seed_dictionary, 
                       window=5, min_count=5, epochs=10)
```

Train bilingual embeddings from monolingual corpora with seed dictionary.

**Parameters:**
- `source_sentences` (List[str]): List of source language sentences
- `target_sentences` (List[str]): List of target language sentences
- `seed_dictionary` (Dict[str, str]): Dictionary mapping source words to target words
- `window` (int): Context window size
- `min_count` (int): Minimum word frequency
- `epochs` (int): Number of training epochs

**Returns:** self

##### get_nearest_neighbors()

```python
get_nearest_neighbors(word, language="source", k=10, cross_lingual=False)
```

Get k nearest neighbors for a word.

**Parameters:**
- `word` (str): Word to find neighbors for
- `language` (str): 'source' or 'target'
- `k` (int): Number of neighbors
- `cross_lingual` (bool): If True, find neighbors in the other language

**Returns:** List[Tuple[str, float]] - List of (word, similarity) tuples

---

### WordAligner

Word alignment tool for parallel sentences.

#### Constructor

```python
WordAligner(method="statistical")
```

**Parameters:**
- `method` (str): Alignment method ('statistical', 'embedding', 'combined')

#### Methods

##### train_statistical()

```python
train_statistical(parallel_sentences, iterations=5)
```

Train statistical word alignment model (IBM Model 1-like).

**Parameters:**
- `parallel_sentences` (List[Tuple[str, str]]): List of parallel sentence pairs
- `iterations` (int): Number of EM iterations

**Returns:** self

##### align_sentence_pair()

```python
align_sentence_pair(source_sentence, target_sentence, threshold=0.1)
```

Align a sentence pair.

**Parameters:**
- `source_sentence` (str): Source language sentence
- `target_sentence` (str): Target language sentence
- `threshold` (float): Minimum probability threshold for alignments

**Returns:** List[Tuple[int, int, float]] - List of (source_index, target_index, probability) tuples

---

### DictionaryGenerator

Generate bilingual dictionaries using various methods.

#### Constructor

```python
DictionaryGenerator(method="alignment")
```

**Parameters:**
- `method` (str): Generation method ('alignment', 'embedding', 'combined')

#### Methods

##### generate_from_alignment()

```python
generate_from_alignment(aligner, min_count=2, min_confidence=0.1, top_k=5)
```

Generate dictionary from word alignment model.

**Parameters:**
- `aligner` (WordAligner): Trained WordAligner instance
- `min_count` (int): Minimum co-occurrence count
- `min_confidence` (float): Minimum translation probability
- `top_k` (int): Maximum translations per word

**Returns:** self

##### generate_from_embeddings()

```python
generate_from_embeddings(bilingual_embedding, top_k=5, min_similarity=0.3)
```

Generate dictionary from bilingual embeddings.

**Parameters:**
- `bilingual_embedding` (BilingualEmbedding): Trained BilingualEmbedding instance
- `top_k` (int): Maximum translations per word
- `min_similarity` (float): Minimum cosine similarity threshold

**Returns:** self

##### get_translations()

```python
get_translations(word, k=None)
```

Get translations for a word.

**Parameters:**
- `word` (str): Source word
- `k` (int, optional): Number of translations to return (None for all)

**Returns:** List[Tuple[str, float]] - List of (translation, score) tuples

---

### WordNetCreator

Create WordNet-like semantic networks for less-resourced languages.

#### Constructor

```python
WordNetCreator(language)
```

**Parameters:**
- `language` (str): Target language code

#### Methods

##### create_from_embeddings()

```python
create_from_embeddings(embeddings, similarity_threshold=0.7, 
                      min_cluster_size=2, max_cluster_size=10)
```

Create synsets from word embeddings using clustering.

**Parameters:**
- `embeddings` (Dict[str, np.ndarray]): Dictionary of word embeddings
- `similarity_threshold` (float): Minimum similarity for same synset
- `min_cluster_size` (int): Minimum words per synset
- `max_cluster_size` (int): Maximum words per synset

**Returns:** self

##### transfer_from_source_wordnet()

```python
transfer_from_source_wordnet(source_wordnet, dictionary, min_confidence=0.5)
```

Transfer WordNet structure from source language using dictionary.

**Parameters:**
- `source_wordnet` (Dict[str, Set[str]]): Source language WordNet (synset_id -> words)
- `dictionary` (DictionaryGenerator): DictionaryGenerator instance
- `min_confidence` (float): Minimum translation confidence

**Returns:** self

##### get_synonyms()

```python
get_synonyms(word)
```

Get synonyms for a word from all its synsets.

**Parameters:**
- `word` (str): Word to find synonyms for

**Returns:** Set[str] - Set of synonym words

---

## Corpus Readers

### ParallelCorpusReader

Reader for parallel corpora in various formats.

```python
ParallelCorpusReader(source_file, target_file, encoding="utf-8")
```

#### Methods

- `read_sentences(max_lines=None)` - Read all sentences into memory
- `iter_sentences()` - Memory-efficient iterator

### MonolingualCorpusReader

Reader for monolingual corpora.

```python
MonolingualCorpusReader(corpus_file, encoding="utf-8")
```

#### Methods

- `read_sentences(max_lines=None)` - Read all sentences into memory
- `iter_sentences()` - Memory-efficient iterator

### ComparableCorpusReader

Reader for comparable corpora (non-parallel but similar domain).

```python
ComparableCorpusReader(source_file, target_file, encoding="utf-8")
```

#### Methods

- `read_documents(max_docs=None)` - Read comparable documents

---

## Utility Functions

### preprocess_text()

```python
preprocess_text(text, lowercase=True, remove_punctuation=False)
```

Basic text preprocessing.

### tokenize()

```python
tokenize(text, method="simple")
```

Tokenize text using specified method ('simple' or 'nltk').
