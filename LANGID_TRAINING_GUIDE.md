## Language ID Model Training Guide

Comprehensive guide for training custom language identification models with additional data for new or existing languages.

## Table of Contents

1. [Overview](#overview)
2. [Installation](#installation)
3. [Quick Start](#quick-start)
4. [Data Preparation](#data-preparation)
5. [Training Models](#training-models)
6. [Evaluation](#evaluation)
7. [Model Management](#model-management)
8. [Use Cases](#use-cases)
9. [API Reference](#api-reference)

## Overview

The Language ID Training module provides tools for:

- **Training custom FastText models** for language identification
- **Adding support for new languages** to existing models
- **Improving accuracy** for specific languages or domains
- **Fine-tuning** pre-trained models with additional data
- **Evaluating and benchmarking** model performance
- **Managing** multiple model versions

### Why Train Custom Models?

**Standard language ID models may not work well for:**
- Low-resource languages not in pre-trained models
- Language varieties and dialects
- Domain-specific text (medical, legal, technical)
- Code-mixed or transliterated text
- Historical or archaic language forms

**Custom training enables:**
- Support for any language with training data
- Higher accuracy for your specific use case
- Control over model size and speed
- Incremental improvement with new data

## Installation

### Required Dependencies

```bash
# Core dependencies
pip install fasttext numpy

# For data processing
pip install scikit-learn

# Optional: for parallel corpus extraction
pip install sentencepiece
```

### FastText Installation

#### Option 1: Python API (Recommended)

```bash
pip install fasttext
```

#### Option 2: Official Binary

```bash
wget https://github.com/facebookresearch/fastText/archive/v0.9.2.zip
unzip v0.9.2.zip
cd fastText-0.9.2
make
```

## Quick Start

### Basic Training Example

```python
from bilingual_embeddings.langid.training import (
    LanguageIDDataPreparer,
    FastTextLangIDTrainer
)

# 1. Prepare data
preparer = LanguageIDDataPreparer()

# Add training samples for each language
preparer.add_samples('en', english_texts)
preparer.add_samples('hi', hindi_texts)
preparer.add_samples('es', spanish_texts)

# Split into train/dev/test
train_data, dev_data, test_data = preparer.split_data()

# Save in FastText format
preparer.save_fasttext_format('train.txt', train_data)
preparer.save_fasttext_format('test.txt', test_data)

# 2. Train model
trainer = FastTextLangIDTrainer()
model_path = trainer.train(
    training_file='train.txt',
    model_output='my_langid.bin',
    epoch=25,
    lr=0.1
)

# 3. Evaluate
metrics = trainer.test('test.txt')
print(f"Accuracy: {metrics['accuracy']:.4f}")

# 4. Use for prediction
predictions = trainer.predict("This is a test sentence.")
print(f"Detected language: {predictions[0][0]}")
```

## Data Preparation

### Collecting Training Data

#### From Text Files

```python
from bilingual_embeddings.langid.training import LanguageIDDataPreparer

preparer = LanguageIDDataPreparer(
    min_length=10,      # Minimum text length
    max_length=1000,    # Maximum text length
    clean_text=True     # Clean and normalize
)

# Load from file (one sample per line)
preparer.add_from_file(
    language='en',
    file_path='english_corpus.txt',
    max_samples=10000
)

# Load from directory
counts = preparer.add_from_directory(
    data_dir='./language_data',
    pattern='*.txt',
    language_from_filename=True  # e.g., en.txt, hi.txt
)

print(f"Loaded: {counts}")
```

#### From Parallel Corpus

```python
from bilingual_embeddings.langid.training import CorpusCollector

collector = CorpusCollector(output_dir='./langid_data')

# Extract monolingual data from parallel corpus
src_texts, tgt_texts = collector.collect_from_parallel_corpus(
    parallel_file='parallel_en_hi.txt',
    src_lang='en',
    tgt_lang='hi',
    delimiter='\t',
    max_samples=50000
)

print(f"Extracted {len(src_texts)} source texts")
print(f"Extracted {len(tgt_texts)} target texts")
```

#### From Existing Datasets

Recommended sources for training data:

1. **Wikipedia Dumps**:
   - Download: https://dumps.wikimedia.org/
   - Extract text from articles

2. **Common Crawl**:
   - Large web corpus: https://commoncrawl.org/
   - Use langdetect for filtering

3. **OSCAR Corpus**:
   - Multilingual web corpus: https://oscar-corpus.com/
   - Pre-filtered by language

4. **Leipzig Corpora**:
   - News and web text: https://wortschatz.uni-leipzig.de/
   - Available for many languages

5. **Tatoeba**:
   - Sentence collections: https://tatoeba.org/
   - Good for short texts

### Data Augmentation

```python
# Create samples of varying lengths
augmented = collector.create_sentence_samples(
    texts=source_texts,
    min_sentences=1,
    max_sentences=5,
    samples_per_text=3
)

preparer.add_samples('en', augmented)

# Create n-gram samples
ngrams = collector.augment_with_n_grams(
    texts=source_texts,
    min_words=3,
    max_words=20,
    num_samples=1000
)

preparer.add_samples('en', ngrams)
```

### Data Balancing

```python
# Balance dataset across languages
preparer.balance_data(
    target_samples=10000,  # 10K samples per language
    method='undersample'    # or 'oversample'
)

# Check statistics
preparer.print_statistics()
```

### Data Quality

**Best practices:**

- **Minimum samples per language**: 1,000 (recommended: 10,000+)
- **Text variety**: Include different topics, styles, sources
- **Length variation**: Mix of short and long texts (10-500 chars)
- **Clean data**: Remove duplicates, encoding errors, mixed language
- **Representative**: Match your target use case

## Training Models

### Basic Training

```python
from bilingual_embeddings.langid.training import FastTextLangIDTrainer

trainer = FastTextLangIDTrainer(verbose=True)

# Train with default parameters
model_path = trainer.train(
    training_file='train.txt',
    model_output='langid_model.bin'
)
```

### Custom Hyperparameters

```python
model_path = trainer.train(
    training_file='train.txt',
    model_output='langid_model.bin',
    # Learning
    lr=0.1,              # Learning rate
    epoch=25,            # Training epochs
    # Architecture
    dim=100,             # Embedding dimension
    ws=5,                # Context window size
    # N-grams
    word_ngrams=2,       # Word n-gram length
    min_n=2,             # Min character n-gram
    max_n=5,             # Max character n-gram
    # Other
    loss='softmax',      # Loss function
    thread=4,            # CPU threads
    verbose=2            # Verbosity level
)
```

### Hyperparameter Optimization

```python
# Automatic hyperparameter search
param_grid = {
    'lr': [0.05, 0.1, 0.2],
    'dim': [50, 100, 200],
    'epoch': [10, 25, 50],
    'word_ngrams': [1, 2, 3]
}

best_params, best_score = trainer.hyperparameter_search(
    training_file='train.txt',
    validation_file='dev.txt',
    param_grid=param_grid,
    metric='f1'
)

print(f"Best parameters: {best_params}")
print(f"Best F1: {best_score:.4f}")

# Train final model with best parameters
trainer.train('train.txt', 'final_model.bin', **best_params)
```

### Adding New Languages

**Scenario**: You have a model for English and Spanish, and want to add Hindi.

```python
# 1. Prepare new language data
preparer = LanguageIDDataPreparer()
preparer.add_from_file('hi', 'hindi_corpus.txt')

train_data, _, _ = preparer.split_data()
preparer.save_fasttext_format('hindi_train.txt', train_data)

# 2. Fine-tune existing model
trainer = FastTextLangIDTrainer()

new_model = trainer.train_incremental(
    base_model='existing_model.bin',
    new_training_file='hindi_train.txt',
    output_model='model_with_hindi.bin',
    epochs=10,
    lr=0.01  # Lower learning rate for fine-tuning
)

# 3. Test on new language
result = trainer.predict("यह एक हिंदी वाक्य है।")
print(f"Detected: {result[0][0]} (confidence: {result[0][1]:.2f})")
```

### Improving Existing Languages

**Scenario**: Improve accuracy for a specific language with more data.

```python
# 1. Combine old and new training data
preparer = LanguageIDDataPreparer()

# Load existing training data
preparer.add_from_file('en', 'old_english_data.txt')
preparer.add_from_file('es', 'old_spanish_data.txt')

# Add new data for Spanish (to improve it)
preparer.add_from_file('es', 'new_spanish_data.txt')

# 2. Re-train model
train_data, dev_data, test_data = preparer.split_data()
preparer.save_fasttext_format('combined_train.txt', train_data)

trainer = FastTextLangIDTrainer()
model = trainer.train(
    'combined_train.txt',
    'improved_model.bin',
    epoch=30  # More epochs for better learning
)
```

### Model Quantization

Reduce model size for deployment:

```python
# Quantize model (typically 10-100x smaller)
quantized_path = trainer.quantize(
    output_model='langid_quantized.ftz',
    qnorm=False,    # Quantize normalization
    retrain=False,  # Retrain after quantization
    cutoff=0        # Cutoff threshold
)

print(f"Quantized model: {quantized_path}")

# Original: ~100MB -> Quantized: ~1-10MB
```

## Evaluation

### Basic Evaluation

```python
from bilingual_embeddings.langid.training import LanguageIDEvaluator

# Prepare test data
test_data = {
    'en': english_test_texts,
    'hi': hindi_test_texts,
    'es': spanish_test_texts
}

# Create prediction function
def predict_fn(text):
    predictions = trainer.predict(text, k=1)
    return predictions[0]  # (language, confidence)

# Evaluate
evaluator = LanguageIDEvaluator(verbose=True)
metrics = evaluator.evaluate(test_data, predict_fn)

# Results
print(f"Overall accuracy: {metrics['accuracy']:.4f}")
print(f"Macro F1: {metrics['macro_f1']:.4f}")
print(f"Avg inference time: {metrics['avg_inference_time']:.2f} ms")

# Per-language metrics
for lang, m in metrics['per_language'].items():
    print(f"{lang}: P={m['precision']:.3f}, R={m['recall']:.3f}, F1={m['f1']:.3f}")

# Confusion matrix
evaluator.print_confusion_matrix()
```

### Benchmarking

```python
from bilingual_embeddings.langid.training import BenchmarkSuite

benchmark = BenchmarkSuite(output_dir='./benchmark_results')

# Benchmark by text length
length_results = benchmark.benchmark_by_length(
    test_data=test_data,
    predict_fn=predict_fn,
    length_bins=[
        (0, 20),    # Very short
        (20, 50),   # Short
        (50, 100),  # Medium
        (100, 500)  # Long
    ]
)

# Benchmark similar language pairs
similar_results = benchmark.benchmark_similar_languages(
    test_data=test_data,
    predict_fn=predict_fn,
    similar_pairs=[
        ('en', 'es'),   # English-Spanish
        ('hi', 'ur'),   # Hindi-Urdu
        ('pt', 'es')    # Portuguese-Spanish
    ]
)

# Save results
benchmark.save_results(length_results, 'length_benchmark.json')
```

### Model Comparison

```python
# Compare multiple models
models = {
    'fasttext_v1': predict_fn_v1,
    'fasttext_v2': predict_fn_v2,
    'glotlid': predict_fn_glotlid
}

comparison = evaluator.compare_models(test_data, models)

# Results show accuracy, F1, and speed for each model
```

## Model Management

### Model Registry

```python
from bilingual_embeddings.langid.training import ModelManager

manager = ModelManager(models_dir='./langid_models')

# Register a trained model
model_id = manager.register_model(
    model_path='langid_model.bin',
    model_name='multilingual_v1',
    version='1.0',
    backend='fasttext',
    languages=['en', 'hi', 'es', 'fr', 'de'],
    training_samples={
        'en': 50000,
        'hi': 30000,
        'es': 40000,
        'fr': 35000,
        'de': 32000
    },
    metrics={
        'accuracy': 0.96,
        'macro_f1': 0.95,
        'avg_inference_time': 2.5
    },
    description='Multilingual model for 5 European + Indic languages',
    hyperparameters={
        'epoch': 25,
        'lr': 0.1,
        'dim': 100
    }
)

print(f"Registered: {model_id}")
```

### Listing and Querying Models

```python
# List all models
manager.print_registry()

# List models for specific backend
fasttext_models = manager.list_models(backend='fasttext')

# List models supporting a language
hindi_models = manager.list_models(language='hi')

# Get best model for specific languages
best_model_id = manager.get_best_model(
    backend='fasttext',
    languages=['en', 'hi'],
    metric='accuracy'
)

print(f"Best model: {best_model_id}")
```

### Model Comparison

```python
# Compare registered models
manager.compare_models(
    model_ids=['multilingual_v1_fasttext', 'multilingual_v2_fasttext'],
    metrics=['accuracy', 'macro_f1', 'avg_inference_time']
)
```

### Exporting Models

```python
# Export model for deployment
export_path = manager.export_model(
    model_id='multilingual_v1_fasttext',
    export_path='./production_models/langid',
    include_metadata=True
)

print(f"Model exported to: {export_path}")
```

## Use Cases

### Use Case 1: Adding Support for a Low-Resource Language

**Problem**: Need language ID for a language not in pre-trained models (e.g., Bhojpuri).

```python
# 1. Collect training data
collector = CorpusCollector()
bho_texts = collector.collect_from_monolingual_corpus(
    corpus_file='bhojpuri_corpus.txt',
    language='bho',
    max_samples=10000
)

# 2. Prepare data
preparer = LanguageIDDataPreparer()
preparer.add_samples('bho', bho_texts)

# Also add related languages to avoid confusion
preparer.add_from_file('hi', 'hindi_corpus.txt')
preparer.add_from_file('mai', 'maithili_corpus.txt')

# 3. Train model
train_data, _, test_data = preparer.split_data()
preparer.save_fasttext_format('train.txt', train_data)

trainer = FastTextLangIDTrainer()
model = trainer.train('train.txt', 'bhojpuri_langid.bin', epoch=30)

# 4. Evaluate
preparer.save_fasttext_format('test.txt', test_data)
metrics = trainer.test('test.txt')
print(f"Accuracy: {metrics['accuracy']:.4f}")
```

### Use Case 2: Domain-Specific Language ID

**Problem**: Legal document language ID needs higher accuracy than general models.

```python
# 1. Collect domain-specific data
preparer = LanguageIDDataPreparer()

# Add legal texts
preparer.add_from_directory(
    data_dir='./legal_corpus',
    pattern='*.txt',
    language_from_filename=True
)

# 2. Create domain-specific samples
collector = CorpusCollector()

for lang, texts in preparer.data.items():
    # Extract legal terminology n-grams
    ngrams = collector.augment_with_n_grams(
        texts, min_words=5, max_words=15, num_samples=5000
    )
    preparer.add_samples(lang, ngrams)

# 3. Train with appropriate hyperparameters
train_data, _, _ = preparer.split_data()
preparer.save_fasttext_format('legal_train.txt', train_data)

trainer = FastTextLangIDTrainer()
model = trainer.train(
    'legal_train.txt',
    'legal_langid.bin',
    epoch=50,          # More epochs for domain specialization
    dim=150,           # Higher dimension for complex terminology
    word_ngrams=3      # Longer n-grams for legal phrases
)
```

### Use Case 3: Improving Accuracy for Similar Languages

**Problem**: Model confuses Hindi and Urdu.

```python
# 1. Collect balanced data for both languages
preparer = LanguageIDDataPreparer()
preparer.add_from_file('hi', 'hindi_corpus.txt', max_samples=50000)
preparer.add_from_file('ur', 'urdu_corpus.txt', max_samples=50000)

# Balance the data
preparer.balance_data(target_samples=50000, method='undersample')

# 2. Add distinctive features
# Include script-specific samples
preparer.add_samples('hi', hindi_devanagari_only_texts)
preparer.add_samples('ur', urdu_perso_arabic_only_texts)

# 3. Train with character n-grams (captures script differences)
train_data, _, test_data = preparer.split_data()
preparer.save_fasttext_format('hi_ur_train.txt', train_data)

trainer = FastTextLangIDTrainer()
model = trainer.train(
    'hi_ur_train.txt',
    'hindi_urdu_langid.bin',
    min_n=2,           # Character bigrams
    max_n=6,           # Up to 6-character n-grams
    word_ngrams=3,     # Word trigrams
    epoch=40
)

# 4. Benchmark on similar languages
preparer.save_fasttext_format('hi_ur_test.txt', test_data)
benchmark = BenchmarkSuite()

test_data_dict = {lang: texts for lang, texts in preparer.data.items()}
results = benchmark.benchmark_similar_languages(
    test_data_dict,
    lambda t: trainer.predict(t)[0],
    [('hi', 'ur')]
)
```

### Use Case 4: Incremental Learning

**Problem**: Model trained on news text, need to adapt to social media.

```python
# 1. Start with existing news model
base_model = 'news_langid.bin'

# 2. Collect social media data
preparer = LanguageIDDataPreparer(
    min_length=5,      # Social media has shorter texts
    max_length=280     # Tweet length
)

# Add social media data
preparer.add_from_file('en', 'twitter_en.txt')
preparer.add_from_file('es', 'twitter_es.txt')
preparer.add_from_file('hi', 'twitter_hi.txt')

# 3. Augment with variations (emojis, hashtags, etc.)
# ... add augmented data ...

# 4. Fine-tune
train_data, _, _ = preparer.split_data()
preparer.save_fasttext_format('social_train.txt', train_data)

trainer = FastTextLangIDTrainer()
adapted_model = trainer.train_incremental(
    base_model=base_model,
    new_training_file='social_train.txt',
    output_model='news_social_langid.bin',
    epochs=15,
    lr=0.01  # Lower LR to preserve news knowledge
)
```

## API Reference

### LanguageIDDataPreparer

**Constructor:**
```python
LanguageIDDataPreparer(
    min_length: int = 10,
    max_length: int = 1000,
    clean_text: bool = True,
    lowercase: bool = False
)
```

**Key Methods:**
- `add_samples(language, texts)`: Add training samples
- `add_from_file(language, file_path)`: Load from file
- `add_from_directory(data_dir)`: Load from directory
- `balance_data(target_samples, method)`: Balance dataset
- `split_data(train_ratio, dev_ratio, test_ratio)`: Split data
- `save_fasttext_format(output_file, data)`: Save in FastText format
- `get_statistics()`: Get dataset statistics

### FastTextLangIDTrainer

**Constructor:**
```python
FastTextLangIDTrainer(
    model_path: Optional[str] = None,
    verbose: bool = True
)
```

**Key Methods:**
- `train(training_file, model_output, **params)`: Train model
- `train_incremental(base_model, new_training_file, output_model)`: Fine-tune
- `predict(text, k, threshold)`: Predict language(s)
- `test(test_file, k)`: Evaluate on test set
- `quantize(output_model)`: Compress model
- `hyperparameter_search(training_file, validation_file, param_grid)`: Optimize
- `load(model_path)`: Load trained model

### LanguageIDEvaluator

**Key Methods:**
- `evaluate(test_data, predict_fn)`: Evaluate model
- `print_results()`: Print evaluation results
- `print_confusion_matrix()`: Print confusion matrix
- `compare_models(test_data, models)`: Compare multiple models

### ModelManager

**Key Methods:**
- `register_model(model_path, model_name, ...)`: Register model
- `list_models(backend, language)`: List models
- `get_best_model(backend, languages, metric)`: Find best model
- `compare_models(model_ids, metrics)`: Compare models
- `export_model(model_id, export_path)`: Export for deployment

## Best Practices

### Training Data

1. **Quantity**: Aim for 10,000+ samples per language
2. **Quality**: Clean, deduplicated, representative data
3. **Balance**: Similar amounts of data per language
4. **Variety**: Multiple domains, styles, text lengths
5. **Scripts**: Include different scripts for multi-script languages

### Model Training

1. **Start simple**: Use default hyperparameters first
2. **Iterate**: Gradually improve with hyperparameter search
3. **Validate**: Always use held-out validation set
4. **Monitor**: Check for overfitting (train vs. dev accuracy)
5. **Document**: Keep track of data sources, parameters, metrics

### Evaluation

1. **Representative test set**: Match production distribution
2. **Multiple metrics**: Accuracy, F1, confusion matrix, speed
3. **Edge cases**: Test on short texts, mixed language, etc.
4. **Comparative**: Benchmark against baselines
5. **Production testing**: A/B test in real environment

### Deployment

1. **Quantize**: Reduce model size for production
2. **Version**: Use semantic versioning (v1.0.0, v1.1.0, etc.)
3. **Monitor**: Track accuracy on production data
4. **Update**: Retrain periodically with new data
5. **Fallback**: Have backup model for critical applications

## Troubleshooting

### Low Accuracy

**Possible causes:**
- Insufficient training data
- Imbalanced dataset
- Similar languages not distinguished
- Wrong hyperparameters

**Solutions:**
- Collect more data (especially for confused languages)
- Balance dataset
- Add character n-grams (min_n, max_n)
- Run hyperparameter search
- Check for label errors in training data

### Slow Inference

**Solutions:**
- Quantize model (10-100x speedup)
- Reduce dimension (dim parameter)
- Use smaller vocabulary (min_count parameter)
- Use hierarchical softmax (loss='hs')

### Model Too Large

**Solutions:**
- Quantize model
- Reduce dimension (dim=50 instead of 100)
- Reduce bucket size (bucket=100000 instead of 2000000)
- Limit vocabulary (min_count=5 instead of 1)

### Poor Performance on Short Texts

**Solutions:**
- Include more short texts in training
- Reduce min_n and max_n (e.g., min_n=1, max_n=3)
- Lower min_length during data preparation
- Use character-level features

## References

1. [FastText](https://fasttext.cc/) - Official documentation
2. [Bag of Tricks for Efficient Text Classification](https://arxiv.org/abs/1607.01759) - FastText paper
3. [GlotLID](https://github.com/cisnlp/GlotLID/) - Multi-language identification
4. Wikipedia Language Identification - Best practices

## Citation

If you use this training framework, please cite:

```bibtex
@software{bilingual_embeddings_langid,
  title={BilingualEmbeddings Language ID Training Module},
  author={Bhaashik Project},
  year={2024},
  url={https://github.com/bhaashik/BilingualEmbeddings}
}
```
