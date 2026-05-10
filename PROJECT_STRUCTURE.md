# Project Structure

## Overview

BilingualEmbeddings (v5.2.0) is a comprehensive framework for building bilingual word
embeddings and cross-lingual representations for less-resourced language pairs. The project
supports multiple embedding models, alignment techniques, transformer pretraining, corpus
repair, and language identification — providing the full pipeline from noisy parallel data
through trained bilingual representations, with visualization and integration capabilities.

## Package Aliases

Four package names all resolve to the same implementation in `bilingual_embeddings/`:

| Import | Role |
|--------|------|
| `bhaashik.embeddings` | BhaashikKit ecosystem public surface |
| `biembed` | Canonical short alias for researchers and developers |
| `bi_embed` | Legacy compatibility alias |
| `bilingual_embeddings` | Implementation tree and internal imports |

Always add new code to `bilingual_embeddings/`; all aliases pick it up automatically via
`__path__` redirect.

## Directory Structure

```
BilingualEmbeddings/
├── bilingual_embeddings/              # Main package
│   ├── __init__.py
│   ├── py.typed                       # PEP 561 marker
│   │
│   ├── core/                          # Core abstractions
│   │   ├── __init__.py
│   │   ├── base.py                    # BaseEmbedding, BaseAligner, BaseMapper ABCs
│   │   ├── config.py                  # YAML Config class (dot-notation access)
│   │   └── pipeline.py               # EmbeddingPipeline orchestration
│   │
│   ├── data/                          # Data loading and preprocessing
│   │   ├── __init__.py
│   │   ├── loaders.py                 # Parallel, comparable, monolingual corpus loaders
│   │   └── preprocessors.py          # Text normalization and tokenization
│   │
│   ├── models/                        # Embedding models
│   │   ├── __init__.py
│   │   ├── word2vec.py                # Word2Vec (skip-gram / CBOW via Gensim)
│   │   ├── fasttext.py                # FastText subword embeddings
│   │   ├── transformer.py             # BERT/mBERT contextual embeddings
│   │   └── bilingual.py               # BilingualMapper cross-lingual wrapper
│   │
│   ├── alignment/                     # Word alignment and cross-lingual mapping
│   │   ├── __init__.py
│   │   ├── aligners.py                # Statistical / neural / hybrid aligners
│   │   ├── mapping.py                 # Linear, Orthogonal (Procrustes), NonLinear mappers
│   │   ├── word_aligner.py            # AwesomeAligner — mBERT neural word alignment
│   │   ├── dedicated_layer.py         # AlignmentLayer, TransformerWordAligner (Song 2020)
│   │   ├── alignment_trainer.py       # AlignmentTrainer — DAPT → NMT → alignment pipeline
│   │   ├── concentration_loss.py      # Concentration / sharpness regularisation losses
│   │   ├── supervision.py             # Supervised signal utilities for alignment training
│   │   └── adversarial/               # MUSE-style unsupervised alignment (requires PyTorch)
│   │       ├── __init__.py
│   │       ├── discriminator.py       # GAN discriminator
│   │       ├── refinement.py          # ProcrustesRefiner, CSLSMatcher
│   │       ├── trainer.py             # AdversarialAligner trainer
│   │       └── wsd.py                 # WSD-based seed dictionary extraction
│   │
│   ├── pretrain/                      # Transformer bilingual pretraining
│   │   ├── __init__.py
│   │   ├── config.py                  # PretrainConfig — shared hyperparameter dataclass
│   │   ├── data.py                    # MonolingualDataset, ParallelToMonolingualDataset
│   │   ├── tlm_data.py                # TLMExample, build_tlm_examples, mix_mlm_tlm_texts
│   │   ├── mlm_trainer.py             # BilingualMLMTrainer — MLM on mono + parallel data
│   │   ├── distillation.py            # distillation_loss, make_distillation_mlm_trainer_class
│   │   ├── lexical_trainer.py         # combine_mlm_and_lexical_loss, make_lexical_mlm_trainer_class
│   │   ├── losses.py                  # LexicalAnchorPair, lexical_anchor_loss, build_lexical_anchor_pairs
│   │   ├── model_merger.py            # BilingualizationConfig, ModelMerger: vocab union + embedding init
│   │   └── joint_trainer.py           # JointBilingualConfig, JointBilingualTrainer, contrastive_alignment_loss
│   │
│   ├── vocab/                         # Vocabulary and embedding surgery
│   │   ├── __init__.py
│   │   ├── shared_vocab.py            # prepare_tokenizer, train_shared_bpe
│   │   ├── embedding_transplant.py    # TransplantConfig, initialize_added_embeddings
│   │   ├── tokenizer_extension.py     # Extend tokenizer with target-language tokens
│   │   └── token_selection.py         # Token candidate selection for vocab extension
│   │
│   ├── anchors/                       # Cross-lingual anchor words
│   │   ├── __init__.py
│   │   ├── mapping.py                 # AnchorMapping, build_anchor_mapping, mine_anchors
│   │   └── vectors.py                 # VectorStore, train_hashed_subword_vectors
│   │
│   ├── dictionary/                    # Bilingual dictionary induction
│   │   ├── __init__.py
│   │   ├── generator.py               # CSLS-based bilingual dictionary generation
│   │   ├── wordnet.py                 # WordNet-like structure construction
│   │   └── evaluator.py               # Precision@K, MRR, Coverage metrics
│   │
│   ├── evaluation/                    # Evaluation pipelines
│   │   ├── __init__.py
│   │   ├── alignment.py               # Word alignment evaluation (AER, F1)
│   │   ├── lexicon.py                 # Lexicon / dictionary evaluation
│   │   ├── tokenization.py            # Tokenization evaluation utilities
│   │   └── reports.py                 # Report generation helpers
│   │
│   ├── lexicon/                       # Bilingual lexicon utilities
│   │   ├── __init__.py
│   │   ├── extract.py                 # Lexicon extraction from aligned corpora
│   │   ├── merge.py                   # Merge multiple lexicons
│   │   ├── score.py                   # Lexicon pair scoring
│   │   ├── stats.py                   # Lexicon statistics
│   │   └── io.py                      # Lexicon I/O (TSV, JSON)
│   │
│   ├── nmt/                           # Neural machine translation utilities
│   │   ├── __init__.py
│   │   ├── data.py                    # NMT dataset helpers
│   │   ├── model.py                   # NMT model wrappers
│   │   └── trainer.py                 # NMT fine-tuning trainer
│   │
│   ├── visualization/                 # Embedding and alignment visualisation
│   │   ├── __init__.py
│   │   ├── embeddings.py              # t-SNE, UMAP, PCA embedding plots
│   │   ├── alignments.py              # Alignment matrix and bipartite graph plots
│   │   └── evaluation.py             # Metrics and learning-curve visualisation
│   │
│   ├── corpus_repair/                 # Noisy parallel corpus repair
│   │   ├── __init__.py
│   │   ├── pipeline.py                # CorpusRepairPipeline, RepairConfig
│   │   ├── detector.py                # Noise detector (swapped pairs, wrong lang, delimiters)
│   │   ├── matcher.py                 # Candidate pair matcher
│   │   ├── corrector.py               # Automated corrector
│   │   ├── sentence_aligner.py        # DPSentenceAligner, AlignmentResult, split_multi_sentence_lines
│   │   ├── bilingual_scorer.py        # BilingualSentenceScorer — embeddings-based pair scoring
│   │   ├── markup_reader.py           # Markup / XML corpus reader
│   │   └── download.py                # NLLB / OPUS corpus downloader
│   │
│   ├── langid/                        # Language identification
│   │   ├── __init__.py
│   │   ├── identifier.py              # Multi-backend LangID dispatcher
│   │   ├── indic_markers.py           # BinaryLangDetector, LANG_ALIASES, LANGUAGE_MARKERS
│   │   ├── cleaners.py                # IndicLangDetector — rule-based Devanagari discrimination
│   │   ├── aligners.py                # Language-aware alignment helpers
│   │   ├── glotlid_backend.py         # GlotLID backend wrapper
│   │   └── training/                  # Custom FastText LangID model training
│   │       ├── __init__.py
│   │       ├── data_prep.py           # Training data preparation
│   │       ├── fasttext_trainer.py    # FastText LID trainer
│   │       ├── evaluator.py           # LID model evaluator
│   │       └── model_manager.py       # Model download and caching
│   │
│   ├── indic/                         # Indic language utilities
│   │   ├── __init__.py
│   │   ├── languages.py               # Indic language metadata and code tables
│   │   └── normalization.py           # Unicode / WX / Devanagari normalization
│   │
│   ├── interop/                       # External system integrations
│   │   ├── __init__.py
│   │   ├── java_bridge.py             # JPype JVM bridge for Bhaashik tools
│   │   ├── django_api.py              # Django REST API generation
│   │   └── django_langid_api.py       # Django REST API for language ID endpoints
│   │
│   ├── utils/                         # Shared utilities
│   │   ├── __init__.py
│   │   ├── io.py                      # Embedding and dictionary I/O (bin, text, HDF5, pickle)
│   │   ├── metrics.py                 # Cosine similarity, AER, and evaluation metrics
│   │   ├── logging.py                 # Structured logging and progress tracking
│   │   └── checkpointing.py           # Training checkpoint management
│   │
│   │   # ── CLI entry-point modules ──────────────────────────────────
│   ├── cli.py                         # biembed dispatcher + train_command + repair_corpus_command
│   ├── alignment_cli.py               # biembed-align — learn linear/orthogonal mapping from .npy matrices
│   ├── anchors_cli.py                 # biembed-anchors — anchor word extraction and mapping
│   ├── evaluate_cli.py                # biembed-evaluate — evaluate bilingual dictionaries
│   ├── clean_corpus_cli.py            # biembed-clean-corpus — filter mono/parallel corpora by LangID
│   ├── corpus_repair_cli.py           # biembed-repair-corpus — full corpus repair pipeline
│   ├── indic_normalize_cli.py         # biembed-indic-normalize — Unicode / WX normalization
│   ├── joint_train_cli.py             # biembed-joint-train — joint src MLM + tgt MLM + alignment
│   ├── langid_cli.py                  # biembed-langid — per-line language identification
│   ├── lexicon_cli.py                 # biembed-lexicon — lexicon extraction and scoring
│   ├── merge_models_cli.py            # biembed-merge-models — merge two pretrained models
│   ├── similarity_cli.py              # biembed-similarity — bilingual sentence-pair similarity
│   ├── tokenizer_cli.py               # biembed-tokenizer — shared BPE tokenizer training
│   └── word_align_cli.py              # biembed-word-align — neural word alignment
│
├── biembed/                           # Alias package (redirects to bilingual_embeddings/)
├── bi_embed/                          # Legacy alias package
├── bhaashik/                          # BhaashikKit namespace package
│   └── embeddings/                    # → bilingual_embeddings/ via __path__ redirect
│
├── configs/                           # Named configuration profiles
│   ├── indic_lowres_alignment.example.yaml    # Base Indic low-resource alignment profile
│   ├── indic_lowres_alignment.minimal.yaml    # Minimal / CPU-only profile
│   ├── indic_lowres_alignment.strong.yaml     # Full model, strong supervision profile
│   ├── indic_lowres_alignment.indicbert.yaml  # IndicBERTv2 profile
│   └── joint_bilingual_alignment.example.yaml # Joint training example (src MLM + tgt MLM + alignment)
│
├── scripts/                           # One-off training and evaluation scripts
│   ├── train_bilingual_embeddings.py  # FastText + Procrustes for Indic pairs
│   ├── train_bilingual_transformer.py # Song et al. (2020) transformer alignment training
│   ├── evaluate_corpus_similarity.py  # Score corpus using bilingual similarity
│   ├── evaluate_cross_dataset.py      # Cross-dataset repair evaluation
│   ├── evaluate_dataset_quality.py    # Parallel dataset quality metrics
│   ├── evaluate_repair_steps.py       # Step-by-step repair evaluation
│   ├── find_alignment_breaks.py       # Detect alignment discontinuities
│   ├── normalize_eval_steps.py        # Normalize evaluation step outputs
│   └── repair_concatenated_corpus.py  # Repair concatenated-file corpora
│
├── notebooks/                         # Jupyter notebooks
│   ├── 01_project_setup.ipynb
│   ├── 02_nllb_data_and_training.ipynb
│   ├── 03_corpus_repair_pipeline.ipynb
│   ├── 04_concatenated_corpus_repair.ipynb
│   ├── 05_dp_sentence_alignment.ipynb
│   ├── 06_language_identification.ipynb
│   ├── 07_repair_evaluation.ipynb
│   ├── 08_biembed_pipeline.ipynb
│   ├── colab/                         # Google Colab variants
│   ├── gpu/                           # GPU-specific variants
│   ├── indic_lowres_alignment/        # Indic low-resource alignment notebooks
│   └── word_alignment/                # 15 word-alignment notebooks × 3 levels × 5 settings
│
├── tests/                             # Automated tests
│   ├── __init__.py
│   └── test_config.py
│
├── examples/                          # Example scripts
│   ├── basic_usage.py
│   ├── advanced_usage.py
│   ├── java_integration.py
│   ├── django_setup.py
│   └── create_sample_data.py
│
├── config.example.yaml                # Full pipeline config example (main desktop / Titan V)
├── config-laptop-gtx1070.yaml         # Laptop config example (GTX 1070 / Pascal)
├── environment.yml                    # Conda env — Python 3.10, main desktop
├── environment-laptop-gtx1070.yml     # Conda env — Python 3.10, laptop GTX 1070
├── pyproject.toml                     # Package metadata, entry points, tool config
├── setup.py                           # Shim for editable installs
├── setup_project.py                   # Automated setup (downloads models, creates dirs)
├── MANIFEST.in
├── requirements.txt                   # Core pip requirements
├── requirements-dev.txt               # Development requirements
├── requirements-full.txt              # All optional extras
├── requirements-adversarial.txt       # Adversarial alignment extras
├── README.md
├── CHANGELOG.md
├── CONTRIBUTING.md
├── INSTALLATION.md
├── QUICKSTART.md
├── SETUP_GUIDE.md
├── CORPUS_REPAIR_GUIDE.md
├── LANGID_GUIDE.md
└── LANGID_TRAINING_GUIDE.md
```

## CLI Entry Points

All commands are registered under the `biembed-` prefix in `pyproject.toml`
`[project.scripts]`. Short `be-` aliases exist for every command.

| Command | Module | Purpose |
|---------|--------|---------|
| `biembed` | `cli.py` | Top-level dispatcher |
| `biembed-train` / `be-train` | `cli.py` | DAPT → NMT → alignment layer training |
| `biembed-align` / `be-align` | `alignment_cli.py` | Learn linear/orthogonal mapping from paired `.npy` matrices |
| `biembed-anchors` / `be-anchors` | `anchors_cli.py` | Anchor word extraction and mapping |
| `biembed-evaluate` / `be-evaluate` | `evaluate_cli.py` | Evaluate generated bilingual dictionaries |
| `biembed-tokenizer` / `be-tokenizer` | `tokenizer_cli.py` | Train shared BPE tokenizer |
| `biembed-clean-corpus` / `be-clean-corpus` | `clean_corpus_cli.py` | Filter mono/parallel corpora by LangID |
| `biembed-indic-normalize` / `be-indic-normalize` | `indic_normalize_cli.py` | Unicode / WX / Devanagari normalization |
| `biembed-lexicon` / `be-lexicon` | `lexicon_cli.py` | Lexicon extraction and scoring |
| `biembed-repair-corpus` / `be-repair-corpus` | `corpus_repair_cli.py` | Full corpus repair pipeline |
| `biembed-langid` / `be-langid` | `langid_cli.py` | Per-line language identification |
| `biembed-similarity` / `be-similarity` | `similarity_cli.py` | Bilingual sentence-pair similarity |
| `biembed-word-align` / `be-word-align` | `word_align_cli.py` | Neural word alignment (AwesomeAligner) |
| `biembed-merge-models` | `merge_models_cli.py` | Merge two pretrained models (vocab union + embedding init) |
| `biembed-joint-train` | `joint_train_cli.py` | Joint src MLM + tgt MLM + contrastive alignment loss |

## Module Description Table

| Module | Key Classes / Functions | Purpose |
|--------|------------------------|---------|
| `core/base.py` | `BaseEmbedding`, `BaseAligner`, `BaseMapper` | ABCs defining all extension points |
| `core/config.py` | `Config` | YAML configuration with dot-notation access |
| `core/pipeline.py` | `EmbeddingPipeline` | Main pipeline orchestration |
| `data/loaders.py` | `ParallelCorpusLoader`, `MonolingualLoader` | Corpus loaders (TSV, JSON, TMX) |
| `data/preprocessors.py` | `TextPreprocessor` | Normalization, tokenization |
| `models/word2vec.py` | `Word2VecEmbedding` | Skip-gram / CBOW via Gensim |
| `models/fasttext.py` | `FastTextEmbedding` | Subword-aware embeddings, OOV-robust |
| `models/transformer.py` | `TransformerEmbedding` | mBERT / multilingual contextual embeddings |
| `models/bilingual.py` | `BilingualMapper` | Cross-lingual embedding space wrapper |
| `alignment/aligners.py` | `StatisticalAligner`, `NeuralAligner`, `HybridAligner` | Word alignment algorithms |
| `alignment/mapping.py` | `LinearMapper`, `OrthogonalMapper`, `NonLinearMapper` | Cross-lingual mapping methods |
| `alignment/word_aligner.py` | `AwesomeAligner` | mBERT cross-attention neural alignment |
| `alignment/dedicated_layer.py` | `AlignmentLayer`, `TransformerWordAligner` | Song et al. (2020) dedicated alignment layer |
| `alignment/alignment_trainer.py` | `AlignmentTrainer`, `AlignmentTrainerConfig` | DAPT → NMT → alignment training pipeline |
| `alignment/concentration_loss.py` | `concentration_loss` | Alignment sharpness regularisation |
| `alignment/supervision.py` | supervision utilities | Supervised signal helpers |
| `alignment/adversarial/` | `AdversarialAligner`, `ProcrustesRefiner`, `CSLSMatcher`, `Discriminator` | MUSE-style unsupervised alignment (PyTorch) |
| `pretrain/config.py` | `PretrainConfig` | Shared hyperparameter dataclass for pretrain modules |
| `pretrain/data.py` | `MonolingualDataset`, `ParallelToMonolingualDataset` | Pretraining dataset classes |
| `pretrain/tlm_data.py` | `TLMExample`, `build_tlm_examples`, `mix_mlm_tlm_texts` | Translation language modelling data construction |
| `pretrain/mlm_trainer.py` | `BilingualMLMTrainer` | MLM on mixed monolingual + parallel data |
| `pretrain/distillation.py` | `distillation_loss`, `make_distillation_mlm_trainer_class` | Knowledge distillation from teacher model |
| `pretrain/lexical_trainer.py` | `combine_mlm_and_lexical_loss`, `make_lexical_mlm_trainer_class` | Lexical-anchor-augmented MLM training |
| `pretrain/losses.py` | `LexicalAnchorPair`, `lexical_anchor_loss`, `build_lexical_anchor_pairs` | Lexical anchor loss primitives |
| `pretrain/model_merger.py` | `BilingualizationConfig`, `ModelMerger` | Merge two pretrained models: vocabulary union and embedding initialisation |
| `pretrain/joint_trainer.py` | `JointBilingualConfig`, `JointBilingualTrainer`, `contrastive_alignment_loss` | Joint src MLM + tgt MLM + contrastive alignment loss training |
| `vocab/shared_vocab.py` | `prepare_tokenizer`, `train_shared_bpe` | Shared BPE tokenizer construction |
| `vocab/embedding_transplant.py` | `TransplantConfig`, `initialize_added_embeddings` | Transplant / initialise embeddings for added tokens |
| `vocab/tokenizer_extension.py` | tokenizer extension utilities | Extend tokenizer with target-language vocabulary |
| `vocab/token_selection.py` | token candidate selection | Select optimal tokens for vocabulary extension |
| `anchors/mapping.py` | `AnchorMapping`, `build_anchor_mapping`, `mine_anchors` | Cross-lingual anchor word mapping |
| `anchors/vectors.py` | `VectorStore`, `train_hashed_subword_vectors` | Anchor vector storage and subword hashing |
| `dictionary/generator.py` | `DictionaryGenerator` | CSLS bilingual dictionary induction |
| `dictionary/wordnet.py` | `WordNetBuilder` | WordNet-like structure construction |
| `dictionary/evaluator.py` | `DictionaryEvaluator` | Precision@K, MRR, Coverage |
| `evaluation/alignment.py` | alignment evaluation utilities | AER, F1 for word alignment |
| `evaluation/lexicon.py` | lexicon evaluation utilities | Lexicon quality metrics |
| `evaluation/reports.py` | `ReportGenerator` | Structured evaluation report output |
| `lexicon/extract.py` | `LexiconExtractor` | Extract bilingual lexicon from aligned corpora |
| `lexicon/merge.py` | `merge_lexicons` | Merge multiple lexicons with deduplication |
| `lexicon/score.py` | `score_lexicon_pairs` | Score lexicon translation pairs |
| `lexicon/stats.py` | lexicon statistics | Coverage, fertility, ambiguity stats |
| `nmt/model.py` | NMT model wrappers | Seq2seq model interface for alignment training |
| `nmt/trainer.py` | NMT trainer | Fine-tuning NMT on parallel data |
| `visualization/embeddings.py` | `EmbeddingVisualizer` | t-SNE, UMAP, PCA plots |
| `visualization/alignments.py` | `AlignmentVisualizer` | Matrix and bipartite graph plots |
| `visualization/evaluation.py` | `EvaluationVisualizer` | Precision curves, learning curves |
| `corpus_repair/pipeline.py` | `CorpusRepairPipeline`, `RepairConfig` | End-to-end corpus repair |
| `corpus_repair/sentence_aligner.py` | `DPSentenceAligner`, `AlignmentResult`, `split_multi_sentence_lines` | DP 1:N sentence re-alignment |
| `corpus_repair/bilingual_scorer.py` | `BilingualSentenceScorer` | Embedding-based sentence-pair quality score |
| `langid/identifier.py` | `LangIDIdentifier` | Multi-backend language ID dispatcher |
| `langid/indic_markers.py` | `BinaryLangDetector`, `LANG_ALIASES`, `LANGUAGE_MARKERS` | Rule-based Devanagari language discrimination |
| `langid/cleaners.py` | `IndicLangDetector` | Same interface as standard langid for Indic languages |
| `langid/training/` | `FastTextLIDTrainer`, `LIDEvaluator` | Custom FastText LID model training and evaluation |
| `indic/languages.py` | language metadata | Indic language code tables and metadata |
| `indic/normalization.py` | `IndicNormalizer` | Unicode / WX / Devanagari normalization |
| `interop/java_bridge.py` | `JavaBridge` | JPype JVM bridge for Bhaashik annotation tools |
| `interop/django_api.py` | `DjangoAPIGenerator` | Generate Django REST API for embeddings |
| `interop/django_langid_api.py` | `DjangoLangIDAPI` | Django REST API for language ID |
| `utils/io.py` | `save_embeddings`, `load_embeddings` | Multi-format embedding I/O |
| `utils/metrics.py` | `cosine_similarity`, `aer` | Common evaluation metrics |
| `utils/checkpointing.py` | `CheckpointManager` | Save and resume training checkpoints |

## Data Flow

```
Parallel corpus (TSV / JSON / TMX)
        │
        ▼
 corpus_repair/             ← clean noise, swap detection, DP re-alignment
        │
        ▼
 langid/                    ← filter wrong-language lines (Indic rule-based or FastText)
        │
        ▼
 data/loaders.py            ← load into memory; data/preprocessors.py tokenises
        │
        ├──► models/        ← train source + target FastText / Word2Vec
        │
        ├──► pretrain/      ← optional: MLM pre-train or jointly fine-tune a transformer
        │    ├── model_merger.py    merge two monolingual pretrained models
        │    └── joint_trainer.py  joint MLM + alignment loss
        │
        ├──► alignment/     ← learn cross-lingual mapping (Procrustes / adversarial)
        │    └── word_aligner.py   AwesomeAligner neural word alignment
        │
        ├──► dictionary/    ← CSLS bilingual dictionary induction
        │
        ├──► evaluation/    ← AER, Precision@K, MRR, Coverage
        │
        └──► visualization/ ← t-SNE / UMAP / PCA plots of aligned space
```

## Key Components

### Core Module (`bilingual_embeddings/core/`)

**Purpose**: Fundamental building blocks for the entire framework.

- **`base.py`**: Three ABCs — `BaseEmbedding` (`train`, `get_vector`, `get_similar_words`,
  `save`, `load`), `BaseAligner` (`train`, `align`, `save`, `load`), `BaseMapper`
  (`learn_mapping`, `map`, `save`, `load`). All extension points inherit from these.
- **`config.py`**: `Config` — YAML-based configuration with hierarchical dot-notation
  access. Used by `EmbeddingPipeline`; separate from `RepairConfig`.
- **`pipeline.py`**: `EmbeddingPipeline` — orchestrates load → train → align → dictionary
  → visualize. Supports step-by-step execution.

### Pretrain Module (`bilingual_embeddings/pretrain/`)

**Purpose**: Transform monolingual pretrained transformers into bilingual representations
without full retraining from scratch.

- **`model_merger.py`** (`BilingualizationConfig`, `ModelMerger`): Merges two separately
  pretrained transformer models by computing the vocabulary union, transplanting embeddings
  from both source and target models, and initialising new tokens from subword neighbours.
  Entry point: `biembed-merge-models`.
- **`joint_trainer.py`** (`JointBilingualConfig`, `JointBilingualTrainer`,
  `contrastive_alignment_loss`): Trains a merged bilingual model with three simultaneous
  objectives — source-side MLM, target-side MLM, and a contrastive alignment loss that pulls
  translation-equivalent sentence representations together. Entry point: `biembed-joint-train`.
- **`mlm_trainer.py`** (`BilingualMLMTrainer`): Standard MLM on mixed mono + parallel data.
- **`distillation.py`**: Knowledge distillation loss; `make_distillation_mlm_trainer_class`
  factory to add distillation to any HuggingFace `Trainer` subclass.
- **`lexical_trainer.py`** / **`losses.py`**: Augment MLM with a lexical anchor loss that
  encourages translation pairs to share embedding space.
- **`data.py`** / **`tlm_data.py`**: Datasets for standard MLM and translation language
  modelling (TLM) objectives.

### Vocab Module (`bilingual_embeddings/vocab/`)

**Purpose**: Vocabulary extension and embedding surgery for multilingual models.

- **`shared_vocab.py`**: Train a shared BPE tokenizer over source + target corpora.
- **`embedding_transplant.py`**: Initialise embeddings for newly added tokens from subword
  neighbours in the existing vocabulary.
- **`tokenizer_extension.py`** / **`token_selection.py`**: Select and add target-language
  tokens to an existing source-language tokenizer.

### Alignment Module (`bilingual_embeddings/alignment/`)

**Purpose**: Align words and embeddings across languages.

Conditional imports guard two optional feature sets:

```python
from bilingual_embeddings.alignment import DEDICATED_ALIGNMENT_AVAILABLE
# AlignmentLayer, TransformerWordAligner, AlignmentTrainer → None when False

from bilingual_embeddings.alignment import ADVERSARIAL_AVAILABLE
# AdversarialAligner, ProcrustesRefiner, CSLSMatcher, Discriminator → None when False
```

**Aligners**: Statistical (IBM-style), neural (attention-based), hybrid.  
**Mappers**: `LinearMapper` (least-squares), `OrthogonalMapper` (Procrustes),
`NonLinearMapper` (neural network).  
**`AwesomeAligner`**: mBERT cross-attention alignment; uses layer 8 by default; outputs
Pharaoh format. Methods: `inter` (higher precision) or `argmax` (every source word aligned).  
**`AlignmentTrainer`**: DAPT → NMT → dedicated alignment layer pipeline (Song et al. 2020).

### Corpus Repair (`bilingual_embeddings/corpus_repair/`)

**Purpose**: Clean noisy parallel corpora before embedding training.

- Detects swapped pairs, wrong-language lines, wrong delimiters, multi-sentence lines.
- `DPSentenceAligner`: DP 1:N / N:1 re-alignment using `BilingualSentenceScorer`.
- CLI supports single files, directory auto-pairing (matches base IDs across subdirectories),
  merge mode, dry-run, and multiple similarity backends (bilingual FastText, LaBSE, LASER).

### LangID Module (`bilingual_embeddings/langid/`)

**Purpose**: Language identification with specialised support for closely related Devanagari
languages that standard tools cannot distinguish (Hindi, Maithili, Magahi, Bhojpuri).

- Backends: `langid` (default), `fasttext`, `lingua`, `glotlid`, `indic` (rule-based).
- `BinaryLangDetector`: classify between exactly two Indic languages using `LANGUAGE_MARKERS`.
- `IndicLangDetector`: same interface as standard langid for Devanagari language sets.
- `training/`: train and evaluate custom FastText LID models.

### Configs (`configs/`)

Named YAML profiles for common experimental setups:

| File | Purpose |
|------|---------|
| `indic_lowres_alignment.example.yaml` | Base Indic low-resource alignment profile |
| `indic_lowres_alignment.minimal.yaml` | Minimal / CPU-only profile |
| `indic_lowres_alignment.strong.yaml` | Full model, strong supervision |
| `indic_lowres_alignment.indicbert.yaml` | IndicBERTv2 profile |
| `joint_bilingual_alignment.example.yaml` | Joint training (src MLM + tgt MLM + alignment) |

## Configuration Systems

**1. `Config` (YAML-based)** — used by `EmbeddingPipeline`:

```python
config = Config('config.example.yaml')
config.get('embedding.model_type')   # dot-notation
```

**2. `RepairConfig` (dict-based)** — used by `CorpusRepairPipeline`:

```python
from biembed.corpus_repair import RepairConfig, CorpusRepairPipeline
config = RepairConfig()
config.set('source_lang', 'bho')
config.set('target_lang', 'hin')
```

These are independent systems; `RepairConfig` does not use YAML files.

## Usage Patterns

### Basic Pipeline

```python
from biembed import Config, EmbeddingPipeline

config = Config('config.example.yaml')
pipeline = EmbeddingPipeline(config)
results = pipeline.run()
```

### Step-by-Step

```python
pipeline = EmbeddingPipeline(config)
pipeline.load_data()
pipeline.train_embeddings()
pipeline.align_embeddings()
dictionary = pipeline.generate_dictionary()
pipeline.visualize()
```

### Model Merging (new in v5.2)

```python
from bilingual_embeddings.pretrain.model_merger import BilingualizationConfig, ModelMerger

cfg = BilingualizationConfig(
    src_model="ai4bharat/indic-bert",
    tgt_model="monsoon-nlp/hindi-bert",
    output_dir="models/merged/bho-hin",
)
merger = ModelMerger(cfg)
merger.merge()
```

### Joint Bilingual Training (new in v5.2)

```python
from bilingual_embeddings.pretrain.joint_trainer import JointBilingualConfig, JointBilingualTrainer

cfg = JointBilingualConfig(
    model_name_or_path="models/merged/bho-hin",
    src_train_file="data/bho.txt",
    tgt_train_file="data/hin.txt",
    alignment_file="data/bho-hin.pharaoh",
    output_dir="models/joint/bho-hin",
)
trainer = JointBilingualTrainer(cfg)
trainer.train()
```

### Adding New Embedding Models

```python
from bilingual_embeddings.core.base import BaseEmbedding

class CustomEmbedding(BaseEmbedding):
    def train(self, corpus): ...
    def get_vector(self, word): ...
    def get_similar_words(self, word, n=10): ...
    def save(self, path): ...
    def load(self, path): ...
```

Register in `models/__init__.py`.

## Extension Points

| Extension | Location | Inherit from |
|-----------|----------|--------------|
| New embedding model | `models/` | `BaseEmbedding` |
| New word aligner | `alignment/aligners.py` | `BaseAligner` |
| New cross-lingual mapper | `alignment/mapping.py` | `BaseMapper` |
| New pretrain objective | `pretrain/` | `BilingualMLMTrainer` or HF `Trainer` |
| New visualisation | `visualization/` | — |

## Optional Dependency Groups

Install with `pip install -e ".[group]"`:

| Group | Key packages |
|-------|-------------|
| `transformers` | `transformers`, `torch`, `sentencepiece`, `huggingface-hub` |
| `word-align` | `transformers`, `torch`, `accelerate` |
| `langid` | `langid`, `lingua-language-detector`, `fasttext` |
| `corpus-repair` | `langid`, `fasttext`, sentence-transformers |
| `nlp` | NLTK, spaCy, SentencePiece |
| `visualization` | Matplotlib, UMAP, Plotly |
| `data` | `datasets` (HuggingFace) |
| `java` | JPype1 |
| `django` | `djangorestframework` |
| `dev` | Black, Flake8, mypy, pytest, coverage |
| `all` | Everything above |

## Testing

```bash
pytest                                          # All tests
pytest tests/test_config.py -v                  # Specific file
pytest tests/test_config.py::test_config_creation -v  # Specific test
pytest -m "not slow"                            # Skip slow tests
pytest --cov=bilingual_embeddings --cov-report=html   # With coverage
```

Active markers: `slow`, `requires_model`, `requires_gpu`, `integration`, `unit`.
Pytest configuration is in `pyproject.toml` under `[tool.pytest.ini_options]`.

## Hardware Configurations

| Config | GPU | Compute Cap. | VRAM | CUDA | AMP dtype |
|--------|-----|-------------|------|------|-----------|
| Main desktop | Titan V (Volta) | 7.0 | 12 GB HBM2 | 12.1 | float16 |
| Laptop | GTX 1070 (Pascal) | 6.1 | 8 GB GDDR5 | 11.8 | float16 |

Pascal (GTX 1070) constraints: no BF16, no Tensor Cores; batch size ≤ 8 for AwesomeAligner,
≤ 16 for LaBSE. Never use `bfloat16` on Pascal.

## External Artifact Storage

```
$BASE_DIR/  (default: ~/nlp_resources)
  models/
    fasttext/     lid.176.bin + cc.{lang}.300.bin
    biembed/      project trained models
  cache/
    huggingface/  HF_HOME
    transformers/ TRANSFORMERS_CACHE
    glotlid/
    biembed/
```

Project-local outputs live inside the repo under `models/` and `output/`.

```bash
export BASE_DIR="$HOME/nlp_resources"
export BHAASHIK_LOWRES_DATA_ROOT="$BASE_DIR"
export HF_HOME="$BASE_DIR/cache/huggingface"
export TRANSFORMERS_CACHE="$BASE_DIR/cache/transformers"
```
