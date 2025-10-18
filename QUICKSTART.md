# BilingualEmbeddings - Quick Start Guide

## Installation

### Option 1: Install from source

```bash
git clone https://github.com/bhaashik/BilingualEmbeddings.git
cd BilingualEmbeddings
pip install -e .
```

### Option 2: Install with optional dependencies

```bash
# Install with all features
pip install -e ".[all]"

# Or install specific features
pip install -e ".[transformers]"  # Transformer models
pip install -e ".[java]"          # Java integration
pip install -e ".[django]"        # Django integration
pip install -e ".[visualization]" # Advanced visualization
```

## Create Sample Data

```bash
python examples/create_sample_data.py
```

This creates:
- `data/parallel_corpus.txt` - Parallel corpus (English-Hindi)
- `data/mono_en.txt` - Monolingual English corpus
- `data/mono_hi.txt` - Monolingual Hindi corpus
- `data/gold_dictionary.json` - Gold standard dictionary

## Basic Usage

### 1. Simple Pipeline

```python
from bilingual_embeddings import Config, EmbeddingPipeline

# Create configuration
config = Config()
config.set('data.parallel_corpus_path', './data/parallel_corpus.txt')
config.set('data.output_dir', './output')

# Run pipeline
pipeline = EmbeddingPipeline(config)
results = pipeline.run()

print(f"Generated dictionary with {len(results['dictionary'])} entries")
```

Run the example:
```bash
python examples/basic_usage.py
```

### 2. Using Configuration File

Create `config.yaml`:
```yaml
languages:
  source: en
  target: hi

data:
  parallel_corpus_path: ./data/parallel_corpus.txt
  output_dir: ./output

embedding:
  model_type: word2vec
  dimension: 300
```

Use it:
```python
from bilingual_embeddings import Config, EmbeddingPipeline

config = Config('config.yaml')
pipeline = EmbeddingPipeline(config)
results = pipeline.run()
```

### 3. Step-by-Step Execution

```python
from bilingual_embeddings import Config, EmbeddingPipeline

config = Config()
config.set('data.parallel_corpus_path', './data/parallel_corpus.txt')

pipeline = EmbeddingPipeline(config)

# Execute step by step
pipeline.load_data()
pipeline.train_embeddings()
pipeline.align_embeddings()
dictionary = pipeline.generate_dictionary('./output/dictionary.json')
pipeline.visualize('./output/embeddings.png')
```

## Common Tasks

### Train Word2Vec Embeddings

```python
from bilingual_embeddings.models import Word2VecEmbedding

corpus = [
    ['hello', 'world'],
    ['machine', 'learning'],
    ['natural', 'language']
]

config = {
    'embedding': {
        'dimension': 100,
        'window': 5,
        'min_count': 1
    }
}

embedding = Word2VecEmbedding(config)
embedding.train(corpus)
embedding.save('./embeddings.bin')
```

### Generate Bilingual Dictionary

```python
from bilingual_embeddings.dictionary import DictionaryGenerator
from bilingual_embeddings.alignment.mapping import OrthogonalMapper

# Assuming you have source_embedding, target_embedding
mapper = OrthogonalMapper({'mapping': {'method': 'orthogonal'}})
mapper.learn_mapping(source_embedding.vectors, target_embedding.vectors)

generator = DictionaryGenerator(
    source_embedding,
    target_embedding,
    mapper,
    {'dictionary': {'top_k': 10, 'use_csls': True}}
)

dictionary = generator.generate()
```

### Visualize Embeddings

```python
from bilingual_embeddings.visualization import EmbeddingVisualizer

config = {'visualization': {'method': 'tsne', 'n_components': 2}}
visualizer = EmbeddingVisualizer(config)

visualizer.plot_embeddings(
    source_embedding,
    target_embedding,
    output_path='./embeddings.png'
)
```

## Java Integration

### Export Embeddings for Java

```python
from bilingual_embeddings.interop import JavaBridge

config = {
    'java_interop': {
        'classpath': './java/lib/*'
    }
}

bridge = JavaBridge(config)

# Export in Word2Vec format
bridge.export_embeddings_to_java(
    embedding,
    './embeddings_for_java.txt',
    format='text'
)
```

### Call Java Methods

```python
with JavaBridge(config) as bridge:
    # Call Java tokenizer
    tokens = bridge.call_java_method(
        'org.bhaashik.tokenizer.Tokenizer',
        'tokenize',
        'Sample text to tokenize'
    )
```

## Django Integration

### Generate Django App

```python
from bilingual_embeddings.interop import DjangoAPI

config = {'django_api': {'export_format': 'json'}}
api = DjangoAPI(config)

# Generate complete Django app
api.generate_django_app('./my_django_app')

# Export embeddings
api.export_embeddings(
    source_embedding,
    target_embedding,
    './my_django_app/data/embeddings'
)
```

### Use in Django Project

1. Copy generated app to your Django project
2. Add to `INSTALLED_APPS` in settings.py
3. Include URLs:
```python
urlpatterns = [
    path('api/embeddings/', include('bilingual_embeddings_api.urls')),
]
```

4. Access API:
```bash
curl http://localhost:8000/api/embeddings/translate/?word=hello&top_k=5
```

## Advanced Features

### Use FastText for OOV Words

```python
config.set('embedding.model_type', 'fasttext')
config.set('embedding.min_n', 3)
config.set('embedding.max_n', 6)
```

### Use Transformer Embeddings

```python
config.set('embedding.model_type', 'transformer')
config.set('embedding.model_name', 'bert-base-multilingual-cased')
```

### Custom Preprocessing

```python
from bilingual_embeddings.data import TextPreprocessor

preprocessor = TextPreprocessor(
    lowercase=True,
    remove_punctuation=True,
    normalize_unicode=True
)

cleaned_text = preprocessor.preprocess("Your text here!")
```

### Evaluate Dictionary

```python
from bilingual_embeddings.dictionary import DictionaryEvaluator

evaluator = DictionaryEvaluator(config.config)
metrics = evaluator.evaluate(
    generated_dictionary,
    gold_dictionary,
    k_values=[1, 5, 10]
)

print(f"Precision@1: {metrics['precision@1']:.4f}")
print(f"MRR: {metrics['mrr']:.4f}")
```

## Troubleshooting

### ImportError: No module named 'gensim'

Install missing dependencies:
```bash
pip install gensim
```

### Memory Error with Large Embeddings

Use lower dimension:
```python
config.set('embedding.dimension', 100)  # Instead of 300
```

### Visualization Not Working

Install visualization dependencies:
```bash
pip install matplotlib scikit-learn
pip install umap-learn  # For UMAP
```

### Java Integration Issues

Ensure JPype is installed:
```bash
pip install jpype1
```

Set correct Java classpath in config.

## Next Steps

1. Read [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for detailed architecture
2. Check [examples/](examples/) for more usage examples
3. See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines
4. Explore the API documentation (coming soon)

## Getting Help

- Open an issue on GitHub
- Check existing issues for solutions
- Read the code documentation (docstrings)

## Resources

- Example data: `examples/create_sample_data.py`
- Configuration template: `config.example.yaml`
- Basic example: `examples/basic_usage.py`
- Advanced example: `examples/advanced_usage.py`
