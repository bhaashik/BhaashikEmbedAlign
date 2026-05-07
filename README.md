# BilingualEmbeddings

A comprehensive framework for creating bilingual word embeddings for less-resourced languages using parallel corpora, word alignment, comparable corpora, monolingual data, and other linguistic resources.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

BilingualEmbeddings enables researchers and developers to create high-quality bilingual word embeddings for language pairs with limited resources. The framework supports multiple embedding algorithms, alignment techniques, and provides extensive tools for dictionary generation, WordNet creation, visualization, and integration with external systems.

Shared heavy artifacts:
- `NLPLowResLangDataCollection` should be treated as the canonical owner for downloaded shared corpora/models.
- Use `BHAASHIK_LOWRES_DATA_ROOT` or `BASE_DIR` to point this project at those shared downloads.
- Keep repo-local outputs such as trained bilingual embeddings, mappings, and reports under this project’s own `models/` and `output/` directories.

### Key Features

- **Multiple Embedding Models**: Word2Vec, FastText, Transformer-based embeddings
- **Flexible Alignment**: Statistical, neural, and hybrid word alignment methods
- **Cross-lingual Mapping**: Linear, orthogonal (Procrustes), and non-linear mapping
- **Adversarial Alignment**: Unsupervised MUSE-style alignment without bilingual dictionaries
- **Dictionary Generation**: Automatic bilingual dictionary creation with CSLS
- **WordNet Creation**: Build WordNet-like structures from bilingual data
- **Language Identification**: Multi-backend support (GlotLID, langid, FastText, Lingua)
- **Corpus Cleaning**: Remove wrong-language, low-quality, and duplicate texts
- **Corpus Alignment**: Align mixed-up parallel corpora using language detection
- **Corpus Repair**: Fix heavily mixed-up corpora (orientation, delimiters, splits, joins, misalignments)
- **Similarity Matching**: SOTA models (LaBSE, LASER, sentence-transformers) for realignment
- **Rich Visualization**: t-SNE, UMAP, PCA visualizations for embeddings and alignments
- **Java Integration**: Bidirectional interoperability with Java projects via JPype
- **Django Integration**: Ready-to-use REST API for web applications
- **Low-Resource Indic Alignment**: ISO 639-3 language profiles, Indic normalization, seed lexicons, bilingual anchors, tokenizer extension, MLM/TLM pretraining, lexical alignment supervision, teacher distillation, and AER evaluation
- **Extensible Architecture**: Plugin-based design for easy customization

### Primary Use Cases

1. **Bilingual Dictionary Generation**: Create dictionaries for low-resource language pairs
2. **WordNet Data Creation**: Build semantic networks and synsets
3. **Cross-lingual NLP**: Enable transfer learning and multilingual applications
4. **Linguistic Research**: Analyze semantic relationships across languages

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/bhaashik/BilingualEmbeddings.git
cd BilingualEmbeddings

# Install the package
pip install -e .

# Or install with specific features
pip install -e ".[langid]"        # Language identification (GlotLID-compatible HF/FastText, etc.)
pip install -e ".[corpus-repair]" # Corpus repair (LaBSE, LASER, etc.)
pip install -e ".[transformers]"  # Transformer models
pip install -e ".[indic-align]"   # Low-resource Indic alignment pipeline
pip install -e ".[django]"        # Django integration

# Or install with all optional dependencies
pip install -e ".[all]"
```

### Basic Usage

```python
from biembed import Config, EmbeddingPipeline

# Configure the pipeline
config = Config()
config.set('languages.source', 'en')
config.set('languages.target', 'hi')
config.set('data.parallel_corpus_path', './data/parallel_corpus.txt')

# Run the complete pipeline
pipeline = EmbeddingPipeline(config)
results = pipeline.run()

# Access the generated dictionary
print(f"Dictionary size: {len(results['dictionary'])}")
```

All four import paths resolve to the same objects:

```python
# BhaashikKit ecosystem (canonical ecosystem path)
from bhaashik.embeddings import Config, EmbeddingPipeline
# Researcher/developer alias (preferred for scripts and notebooks)
from biembed import Config, EmbeddingPipeline
# Implementation/compatibility path (internal use, backward compat)
from bilingual_embeddings import Config, EmbeddingPipeline
# Legacy alias (avoid in new code)
from bi_embed import Config, EmbeddingPipeline
```

### Create Sample Data

```bash
python examples/create_sample_data.py
python examples/basic_usage.py
```

## Architecture

### Project Structure

```
BilingualEmbeddings/
├── biembed/                   # Primary public package alias
├── bi_embed/                  # Secondary public alias
├── bilingual_embeddings/      # Compatibility implementation tree
│   ├── core/                  # Core functionality (config, pipeline, base classes)
│   ├── data/                  # Data loaders and preprocessors
│   ├── models/                # Embedding models (Word2Vec, FastText, Transformer)
│   ├── alignment/             # Word alignment and cross-lingual mapping
│   ├── anchors/               # Bilingual anchor mapping and mining
│   ├── dictionary/            # Dictionary generation and evaluation
│   ├── evaluation/            # Alignment metrics and reports
│   ├── indic/                 # ISO 639-3 Indic profiles and normalization
│   ├── langid/                # Language identification and corpus cleaning
│   ├── lexicon/               # Seed lexicon construction and filtering
│   ├── pretrain/              # MLM/TLM, lexical loss, teacher distillation
│   ├── vocab/                 # Token selection and embedding transplant
│   ├── corpus_repair/         # Parallel corpus repair and normalization
│   ├── visualization/         # Visualization tools
│   ├── interop/               # Java and Django integration
│   └── utils/                 # Utilities (I/O, metrics, logging)
├── examples/                  # Example scripts
├── tests/                     # Unit tests
└── config.example.yaml        # Configuration template
```

### Supported Data Formats

- **Parallel Corpora**: TSV, JSON, TMX, directory-based
- **Monolingual Corpora**: Plain text, JSON
- **Alignments**: Pharaoh format, JSON
- **Dictionaries**: JSON, TSV
- **Embeddings**: Binary, text, Pickle, HDF5

### Supported Models

| Model | Description | Best For |
|-------|-------------|----------|
| **Word2Vec** | Skip-gram/CBOW embeddings | General purpose, fast training |
| **FastText** | Subword-aware embeddings | OOV handling, morphologically rich languages |
| **Transformer** | Contextual embeddings (BERT, mBERT) | High accuracy, semantic understanding |

## Advanced Features

### Step-by-Step Execution

```python
pipeline = EmbeddingPipeline(config)

# Execute each step individually
pipeline.load_data()
pipeline.train_embeddings()
pipeline.align_embeddings()
dictionary = pipeline.generate_dictionary('./output/dictionary.json')
pipeline.visualize('./output/embeddings.png')
```

### Custom Configuration

```yaml
# config.yaml
languages:
  source: en
  target: hi

embedding:
  model_type: fasttext
  dimension: 300
  min_n: 3
  max_n: 6

mapping:
  method: orthogonal

dictionary:
  top_k: 10
  use_csls: true

visualization:
  method: tsne
  perplexity: 30
```

### Evaluation

```python
from biembed.dictionary import DictionaryEvaluator

evaluator = DictionaryEvaluator(config.config)
metrics = evaluator.evaluate(generated_dict, gold_dict, k_values=[1, 5, 10])

print(f"Precision@1: {metrics['precision@1']:.4f}")
print(f"MRR: {metrics['mrr']:.4f}")
```

### Low-Resource Indic Alignment

BilingualEmbeddings v5 completes the repository-local low-resource Indic word-alignment extension. Internally, language metadata uses ISO 639-3 codes such as `bho`, `mai`, `mag`, `awa`, `bra`, `mwr`, `npi`, and bridge `hin`; short aliases such as `hi` are accepted only at input boundaries.

New workflow examples prefer Python script/module CLIs because they work consistently in editable checkouts, notebooks, Colab, Kaggle, and Conda environments. Installed executables such as `biembed`, `biembed-lexicon`, and `biembed-evaluate` remain supported compatibility aliases.

Minimal CPU-safe data preparation:

```bash
python -m bilingual_embeddings.indic_normalize_cli --language bho --input bho.raw.txt --output bho.norm.txt
python -m bilingual_embeddings.indic_normalize_cli --language hin --input hin.raw.txt --output hin.norm.txt

python -m bilingual_embeddings.lexicon_cli extract \
    --source bho.norm.txt --target hin.norm.txt \
    --source-lang bho --target-lang hin \
    --output bho-hin.seed.tsv

python -m bilingual_embeddings.lexicon_cli score \
    --input bho-hin.seed.tsv \
    --output bho-hin.scored.tsv \
    --edit-weight 0.3

python -m bilingual_embeddings.tokenizer_cli select \
    --language bho --corpus bho.norm.txt \
    --existing-vocab base_vocab.txt \
    --lexicon bho-hin.scored.tsv \
    --output bho.added_tokens.jsonl
```

Config-driven alignment fine-tuning with lexical supervision:

```bash
python scripts/train_bilingual_transformer.py \
    --config configs/indic_lowres_alignment.example.yaml \
    --phase align \
    --use-parallel-for-training \
    --alignment-lexicon "$BHAASHIK_LOWRES_DATA_ROOT/dictionaries/bho-hin/seed.tsv" \
    --alignment-lexical-loss-weight 0.1 \
    --align-save-steps 1000 \
    --resume-from-checkpoint latest \
    --device cuda
```

Alignment evaluation:

```bash
python -m bilingual_embeddings.evaluate_cli --task alignment \
    --predicted pred.align \
    --sure gold.sure.align \
    --possible gold.possible.align \
    --output reports/bho-hin.alignment.json

python -m bilingual_embeddings.evaluate_cli --task lexicon \
    --predicted-lexicon bho-hin.mined.tsv \
    --gold-lexicon bho-hin.gold.tsv \
    --output reports/bho-hin.lexicon.json

python -m bilingual_embeddings.evaluate_cli --task tokenization \
    --tokenizer google/muril-base-cased \
    --text bho.norm.txt \
    --output reports/bho.tokenization.json
```

See [docs/indic_lowres_alignment.md](docs/indic_lowres_alignment.md) and the `configs/indic_lowres_alignment.*.yaml` files for complete minimal and strong pipeline templates.
Stage-by-stage and use-case notebooks are in [notebooks/indic_lowres_alignment](notebooks/indic_lowres_alignment), with desktop-GPU, Colab-GPU, and Kaggle-GPU versions plus a deterministic executable smoke-demo workflow.
Long-running pretraining, NMT, and alignment stages support checkpoints through `--pretrain-save-steps`, `--nmt-save-steps`, `--align-save-steps`, and `--resume-from-checkpoint latest`.
Anchor workflows include `python -m bilingual_embeddings.anchors_cli train-fasttext`, `map`, `mine`, and `export-loss-data`; the installed `biembed-anchors` aliases are equivalent. The training command is a deterministic subword-vector fallback for tests and CPU smoke runs, while production-quality fastText artifacts can still be generated externally and passed to the same mapping/mining commands.

## Integration

### Java Integration

```python
from biembed.interop import JavaBridge

bridge = JavaBridge(config.config)

# Export embeddings for Java
bridge.export_embeddings_to_java(
    embedding,
    './embeddings.txt',
    format='text'
)

# Call Java methods
with bridge:
    result = bridge.call_java_method('YourClass', 'yourMethod', args)
```

**Use Case**: Integrate with Bhaashik annotation tool or other Java-based NLP systems.

### Django Integration

```python
from biembed.interop import DjangoAPI

api = DjangoAPI(config.config)

# Generate Django app with REST API
api.generate_django_app('./django_embeddings_app')

# Export data for Django
api.export_embeddings(source_emb, target_emb, './app/data')
```

**API Endpoints**:
- `GET /api/embeddings/translate/?word=hello&top_k=5`
- `GET /api/embeddings/similar/?word=machine&language=source`
- `POST /api/embeddings/batch-translate/`

## Examples

See the [examples/](examples/) directory for complete working examples:

- **basic_usage.py**: Simple end-to-end pipeline
- **advanced_usage.py**: Custom configuration and evaluation
- **corpus_cleaning.py**: Language identification and corpus cleaning
- **clean_real_corpus.py**: Command-line corpus cleaning tool
- **repair_corpus.py**: Parallel corpus repair tool
- **java_integration.py**: Java interoperability examples
- **django_setup.py**: Django app generation
- **create_sample_data.py**: Generate sample data for testing

## Documentation

- [QUICKSTART.md](QUICKSTART.md) - Quick start guide
- [ADVERSARIAL_ALIGNMENT_GUIDE.md](ADVERSARIAL_ALIGNMENT_GUIDE.md) - Unsupervised adversarial alignment guide
- [LANGID_GUIDE.md](LANGID_GUIDE.md) - Language identification and corpus cleaning guide
- [CORPUS_REPAIR_GUIDE.md](CORPUS_REPAIR_GUIDE.md) - Parallel corpus repair guide
- [docs/indic_lowres_alignment.md](docs/indic_lowres_alignment.md) - v5 low-resource Indic alignment guide
- [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) - Detailed architecture documentation
- [CONTRIBUTING.md](CONTRIBUTING.md) - Contribution guidelines
- [config.example.yaml](config.example.yaml) - Configuration template
- [configs/indic_lowres_alignment.example.yaml](configs/indic_lowres_alignment.example.yaml) - Indic alignment config template

## Development

### Setup Development Environment

```bash
# Clone and install in development mode
git clone https://github.com/bhaashik/BilingualEmbeddings.git
cd BilingualEmbeddings
pip install -r requirements-dev.txt
pip install -e .
```

### Run Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=biembed --cov-report=html

# Run specific test
pytest tests/test_config.py -v
```

### Code Quality

```bash
# Format code
black biembed/ bilingual_embeddings/

# Lint
flake8 biembed/ bilingual_embeddings/

# Type checking
mypy biembed/ bilingual_embeddings/
```

## Dependencies

### Core Dependencies
- numpy, scipy
- gensim (Word2Vec, FastText)
- matplotlib, scikit-learn
- pyyaml
- langid (language identification)

### Optional Dependencies
- fasttext-wheel + huggingface_hub for GlotLID-compatible models, lingua (advanced language identification)
- sentence-transformers, laserembeddings (corpus repair and similarity matching)
- transformers, torch (transformer models)
- transformers, torch, sentencepiece, accelerate, datasets (`indic-align` pipeline)
- nltk, spacy (advanced tokenization)
- umap-learn (advanced visualization)
- jpype1 (Java integration)
- djangorestframework (Django integration)

## Citation

If you use BilingualEmbeddings in your research, please cite:

```bibtex
@software{biembed,
  title={BilingualEmbeddings: A Framework for Low-Resource Bilingual Embeddings},
  author={Bhaashik Project},
  year={2024},
  url={https://github.com/bhaashik/BilingualEmbeddings}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Ways to Contribute
- Report bugs and issues
- Suggest new features
- Add new embedding models or alignment methods
- Improve documentation
- Write tutorials and examples

## Support

- **Issues**: [GitHub Issues](https://github.com/bhaashik/BilingualEmbeddings/issues)
- **Discussions**: [GitHub Discussions](https://github.com/bhaashik/BilingualEmbeddings/discussions)

## Acknowledgments

This project is part of the Bhaashik initiative for developing NLP tools and resources for less-resourced languages.

## Related Projects

- [Bhaashik](https://github.com/bhaashik) - Annotation and analysis tools
- Similar projects in multilingual NLP and cross-lingual embeddings

---

**Note**: This is a research framework under active development. APIs may change between versions.
