# BilingualEmbeddings Configuration

## Project Information

- **Name**: BilingualEmbeddings
- **Version**: 0.1.0
- **License**: Apache 2.0
- **Python**: 3.7+

## Features Implemented

### Core Modules

- [x] **BilingualEmbedding**: Create bilingual word embeddings
  - Parallel corpus training
  - Monolingual corpus training with seed dictionaries
  - Cross-lingual similarity search
  - Vector space transformation learning

- [x] **WordAligner**: Statistical word alignment
  - IBM Model 1-like alignment
  - Sentence pair alignment
  - Translation probability estimation

- [x] **DictionaryGenerator**: Automatic dictionary creation
  - Alignment-based generation
  - Embedding-based generation
  - Combined methods
  - Evaluation metrics

- [x] **WordNetCreator**: Semantic network construction
  - Synset creation from embeddings
  - Transfer from source language WordNets
  - Semantic relation discovery
  - Standard format export

- [x] **Corpus Utilities**: Text processing
  - Parallel corpus reading
  - Monolingual corpus reading
  - Comparable corpus reading
  - Text preprocessing and tokenization

### Tools

- [x] **CLI**: Command-line interface for all operations
- [x] **Examples**: Comprehensive usage examples
- [x] **Tests**: Unit tests for core functionality

### Documentation

- [x] **README.md**: Project overview and quick start
- [x] **docs/USAGE.md**: Detailed usage instructions
- [x] **docs/API.md**: API reference documentation
- [x] **docs/TUTORIAL.md**: Step-by-step tutorial
- [x] **CONTRIBUTING.md**: Contribution guidelines

## Supported Use Cases

1. **Low-Resource Language Pairs**
   - Create embeddings with limited parallel data
   - Bootstrap from small seed dictionaries
   - Combine multiple data sources

2. **Dictionary Induction**
   - Automatic bilingual dictionary generation
   - Multiple generation methods
   - Quality evaluation

3. **WordNet Construction**
   - Build semantic networks for new languages
   - Transfer from resource-rich languages
   - Discover semantic relations

4. **Cross-Lingual NLP**
   - Cross-lingual word similarity
   - Translation candidate generation
   - Semantic transfer tasks

## Technical Details

### Algorithms

- **Embeddings**: Word2Vec (Skip-gram/CBOW)
- **Alignment**: IBM Model 1 (EM algorithm)
- **Transformation**: Procrustes analysis (SVD)
- **Clustering**: Similarity-based synset creation

### Data Formats

- **Input**: Plain text (UTF-8), one sentence per line
- **Embeddings**: NumPy binary format (.npy)
- **Dictionary**: TSV or JSON
- **WordNet**: Custom format + standard export

### Performance

- Suitable for datasets from 1K to 1M+ sentence pairs
- Memory-efficient streaming for large corpora
- Parallelized training where possible

## Dependencies

### Core
- numpy: Numerical computing
- scipy: Scientific computing
- scikit-learn: Machine learning utilities

### NLP
- gensim: Word embeddings training
- nltk: Text processing (optional)
- spacy: Advanced NLP (optional)

### Deep Learning (Optional)
- torch: PyTorch for neural models
- transformers: Pre-trained models
- fasttext: FastText embeddings

### Utilities
- pandas: Data manipulation
- tqdm: Progress bars
- pyyaml: Configuration files

## Configuration Options

### Embedding Training

```python
embedding_config = {
    "embedding_dim": 300,      # Vector dimension
    "window": 5,               # Context window
    "min_count": 5,            # Minimum word frequency
    "epochs": 10,              # Training epochs
    "workers": 4,              # Parallel workers
}
```

### Alignment Training

```python
alignment_config = {
    "method": "statistical",   # Alignment method
    "iterations": 5,           # EM iterations
    "threshold": 0.1,          # Alignment threshold
}
```

### Dictionary Generation

```python
dictionary_config = {
    "method": "combined",      # Generation method
    "top_k": 5,               # Max translations per word
    "min_confidence": 0.1,    # Minimum confidence
    "alignment_weight": 0.5,  # Weight for alignment method
}
```

### WordNet Creation

```python
wordnet_config = {
    "similarity_threshold": 0.7,  # Synset similarity
    "min_cluster_size": 2,        # Min words per synset
    "max_cluster_size": 10,       # Max words per synset
}
```

## Future Enhancements

### Planned Features

- [ ] Neural alignment models
- [ ] Contextualized embeddings (BERT-like)
- [ ] Active learning for dictionary refinement
- [ ] Multi-lingual support (>2 languages)
- [ ] Web interface for visualization
- [ ] Pre-trained models for common pairs

### Potential Improvements

- [ ] Faster training with GPU support
- [ ] Incremental training capability
- [ ] Better evaluation metrics
- [ ] More corpus preprocessing options
- [ ] Integration with translation systems

## Known Limitations

1. **Data Requirements**: Needs at least some parallel data
2. **Language Pair**: Currently supports one pair at a time
3. **Memory**: Large vocabularies require significant RAM
4. **Speed**: Training can be slow for large corpora

## Troubleshooting

### Common Issues

1. **Out of Memory**
   - Reduce embedding dimension
   - Process corpus in batches
   - Use smaller vocabulary (increase min_count)

2. **Poor Quality**
   - Increase training data
   - Adjust threshold parameters
   - Try combined methods

3. **Slow Training**
   - Reduce epochs
   - Use smaller test subset
   - Enable parallelization

## Support

- GitHub Issues: Report bugs and request features
- Documentation: Check docs/ directory
- Examples: See examples/ for code samples

## License

Apache License 2.0 - See LICENSE file for details
