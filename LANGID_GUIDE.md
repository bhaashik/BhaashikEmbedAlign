## Language Identification & Corpus Cleaning Guide

This guide covers the language identification and corpus cleaning features added to BilingualEmbeddings, which are essential for working with comparable corpora and mixed-language data.

## Overview

The `bilingual_embeddings.langid` package provides:

1. **Language Identification**: Multi-backend support (GlotLID, langid, FastText, Lingua)
2. **Corpus Cleaning**: Remove wrong-language, low-quality, and duplicate texts
3. **Corpus Alignment**: Align mixed-up parallel corpora using language detection
4. **Django API Integration**: REST API endpoints for all language ID features

## Installation

### Basic (langid only)
```bash
pip install -e .
```

### With GlotLID (Recommended)
```bash
pip install -e ".[langid]"
# Or manually:
pip install glotlid
```

### All Language ID Backends
```bash
pip install langid glotlid fasttext lingua-language-detector
```

## Language Identification

### Supported Backends

| Backend | Pros | Cons | Best For |
|---------|------|------|----------|
| **GlotLID** | High accuracy, many languages | Requires model download | Production use |
| **langid** | Fast, no setup needed | Moderate accuracy | Quick testing |
| **FastText** | Good accuracy, fast | Requires model download | Large-scale processing |
| **Lingua** | Very accurate | Slower | High-precision needs |

### Basic Usage

```python
from bilingual_embeddings.langid import LanguageIdentifier

# Initialize with backend
identifier = LanguageIdentifier(backend='glotlid')

# Identify single text
text = "नमस्ते, यह एक परीक्षण है"
lang, confidence = identifier.identify(text)
print(f"Language: {lang}, Confidence: {confidence:.3f}")
# Output: Language: hi, Confidence: 0.995

# Identify batch
texts = ["Hello world", "Bonjour monde", "Hola mundo"]
results = identifier.identify_batch(texts)
for text, (lang, conf) in zip(texts, results):
    print(f"{text} -> {lang} ({conf:.3f})")
```

### Advanced Features

#### Filter by Language
```python
# Filter texts by language
english_texts = identifier.filter_by_language(
    texts=corpus,
    target_lang='en',
    min_confidence=0.8
)
```

#### Language Statistics
```python
# Get statistics about corpus
stats = identifier.get_language_stats(corpus)
for lang, info in stats.items():
    print(f"{lang}: {info['count']} texts ({info['percentage']:.1f}%)")
    print(f"  Avg confidence: {info['avg_confidence']:.3f}")
```

#### Detect Language Mix
```python
# Separate mixed-language corpus
separated = identifier.detect_language_mix(
    texts=mixed_corpus,
    expected_langs=['en', 'hi', 'es']
)

print(f"English texts: {len(separated['en'])}")
print(f"Hindi texts: {len(separated['hi'])}")
print(f"Other texts: {len(separated['other'])}")
```

## Corpus Cleaning

### Monolingual Corpus Cleaning

```python
from bilingual_embeddings.langid import CorpusCleaner

cleaner = CorpusCleaner(
    language='en',                    # Target language
    min_confidence=0.7,               # Minimum language ID confidence
    min_length=10,                    # Minimum text length (characters)
    max_length=1000,                  # Maximum text length
    remove_duplicates=True            # Remove duplicate texts
)

# Clean corpus
cleaned = cleaner.clean(corpus)

# Get statistics
stats = cleaner.get_stats()
print(f"Kept: {stats['kept']}/{stats['total']}")
print(f"Removed - wrong language: {stats['wrong_language']}")
print(f"Removed - duplicates: {stats['duplicates']}")
```

### Clean from File
```python
cleaner.clean_file(
    input_path='./data/noisy_corpus.txt',
    output_path='./data/clean_corpus.txt'
)
```

### Parallel Corpus Cleaning

```python
from bilingual_embeddings.langid import ParallelCorpusCleaner

cleaner = ParallelCorpusCleaner(
    source_lang='en',
    target_lang='hi',
    min_confidence=0.7,
    max_length_ratio=3.0,             # Max source/target length ratio
    remove_duplicates=True
)

# Clean parallel corpus
cleaned_source, cleaned_target = cleaner.clean(
    source_texts=source_corpus,
    target_texts=target_corpus
)

# Clean from files
cleaner.clean_file(
    source_input='./data/source.txt',
    target_input='./data/target.txt',
    source_output='./data/source_clean.txt',
    target_output='./data/target_clean.txt'
)
```

### Comparable Corpus Cleaning

```python
from bilingual_embeddings.langid import ComparableCorpusCleaner

cleaner = ComparableCorpusCleaner(
    languages=['en', 'hi', 'es'],
    min_confidence=0.7
)

# Separate mixed corpus by language
separated = cleaner.separate_by_language(mixed_texts)

# Clean and separate from file
output_paths = cleaner.clean_mixed_file(
    input_path='./data/mixed_corpus.txt',
    output_dir='./data/separated'
)
# Creates: ./data/separated/en.txt, ./data/separated/hi.txt, etc.
```

## Corpus Alignment

### Align Mixed Corpus

```python
from bilingual_embeddings.langid import LanguageBasedAligner

aligner = LanguageBasedAligner(
    source_lang='en',
    target_lang='hi',
    min_confidence=0.7
)

# Auto-detect pattern
source, target = aligner.align_mixed_corpus(mixed_texts)

# Alternating pattern (EN, HI, EN, HI, ...)
source, target = aligner.align_interleaved_corpus(
    texts=mixed_texts,
    pattern='alternating'
)

# Block pattern (EN block, HI block, EN block, ...)
source, target = aligner.align_interleaved_corpus(
    texts=mixed_texts,
    pattern='blocks'
)
```

### Sentence Alignment

```python
from bilingual_embeddings.langid import SentenceAligner

aligner = SentenceAligner(
    source_lang='en',
    target_lang='hi'
)

# Align by position (with language verification)
pairs = aligner.align_by_position(source_texts, target_texts)

# Align by length similarity
pairs = aligner.align_by_length(source_texts, target_texts, max_ratio=3.0)

# Realign completely mixed corpus
pairs = aligner.realign_corpus(mixed_texts, method='auto')
```

## Command-Line Interface

### Clean Monolingual Corpus
```bash
python examples/clean_real_corpus.py mono \
    --input corpus.txt \
    --output clean_corpus.txt \
    --source-lang en \
    --backend glotlid \
    --min-confidence 0.8
```

### Clean Parallel Corpus
```bash
python examples/clean_real_corpus.py parallel \
    --input source.txt \
    --target-input target.txt \
    --output source_clean.txt \
    --target-output target_clean.txt \
    --source-lang en \
    --target-lang hi \
    --backend glotlid
```

### Separate Mixed Corpus
```bash
python examples/clean_real_corpus.py mixed \
    --input mixed_corpus.txt \
    --output ./separated \
    --languages en hi es \
    --backend glotlid
```

## Django API Integration

### Generate Django App with Language ID

```python
from bilingual_embeddings.interop import DjangoLangIDAPI

api = DjangoLangIDAPI(config.config)

# Generate Django app with language ID endpoints
api.generate_django_langid_app('./my_django_app')
```

### API Endpoints

#### Identify Language
```bash
curl -X POST http://localhost:8000/api/langid/identify/ \
    -H "Content-Type: application/json" \
    -d '{
        "text": "नमस्ते दुनिया",
        "backend": "glotlid"
    }'

# Response:
{
    "text": "नमस्ते दुनिया",
    "language": "hi",
    "confidence": 0.995,
    "backend": "glotlid"
}
```

#### Batch Identification
```bash
curl -X POST http://localhost:8000/api/langid/identify-batch/ \
    -H "Content-Type: application/json" \
    -d '{
        "texts": ["Hello", "Bonjour", "Hola"],
        "backend": "langid"
    }'
```

#### Clean Corpus
```bash
curl -X POST http://localhost:8000/api/langid/clean/ \
    -H "Content-Type: application/json" \
    -d '{
        "texts": ["English text", "हिंदी पाठ", "More English"],
        "language": "en",
        "min_confidence": 0.7,
        "remove_duplicates": true
    }'
```

#### Clean Parallel Corpus
```bash
curl -X POST http://localhost:8000/api/langid/clean-parallel/ \
    -H "Content-Type: application/json" \
    -d '{
        "source_texts": ["Hello world", "Machine learning"],
        "target_texts": ["नमस्ते दुनिया", "मशीन लर्निंग"],
        "source_lang": "en",
        "target_lang": "hi",
        "min_confidence": 0.7
    }'
```

#### Align Mixed Corpus
```bash
curl -X POST http://localhost:8000/api/langid/align/ \
    -H "Content-Type: application/json" \
    -d '{
        "texts": ["Hello", "नमस्ते", "World", "दुनिया"],
        "source_lang": "en",
        "target_lang": "hi",
        "pattern": "alternating"
    }'
```

#### Language Statistics
```bash
curl -X POST http://localhost:8000/api/langid/stats/ \
    -H "Content-Type: application/json" \
    -d '{
        "texts": ["English", "English", "हिंदी", "Español"]
    }'
```

#### Filter by Language
```bash
curl -X POST http://localhost:8000/api/langid/filter/ \
    -H "Content-Type: application/json" \
    -d '{
        "texts": ["English text", "हिंदी पाठ", "More English"],
        "language": "en",
        "min_confidence": 0.5
    }'
```

## Use Cases

### 1. Clean Noisy Web-Scraped Corpus
```python
from bilingual_embeddings.langid import CorpusCleaner, LanguageIdentifier

# Clean noisy web data
identifier = LanguageIdentifier(backend='glotlid')
cleaner = CorpusCleaner(
    language='hi',
    identifier=identifier,
    min_confidence=0.9,  # High threshold for web data
    min_length=20,
    remove_duplicates=True
)

clean_corpus = cleaner.clean(noisy_web_corpus)
```

### 2. Fix Mixed-Up Parallel Corpus
```python
from bilingual_embeddings.langid import LanguageBasedAligner

# Realign corpus where source and target got mixed
aligner = LanguageBasedAligner('en', 'hi')
source_texts, target_texts = aligner.align_mixed_corpus(mixed_data)
```

### 3. Quality Filtering for Embedding Training
```python
from bilingual_embeddings.langid import ParallelCorpusCleaner

# Clean parallel corpus before training embeddings
cleaner = ParallelCorpusCleaner(
    source_lang='en',
    target_lang='hi',
    min_confidence=0.85,
    max_length_ratio=2.5,
    remove_duplicates=True
)

clean_src, clean_tgt = cleaner.clean(source, target)

# Train embeddings on clean data
pipeline = EmbeddingPipeline(config)
# ... use clean_src, clean_tgt
```

### 4. Separate Multilingual Corpus
```python
from bilingual_embeddings.langid import ComparableCorpusCleaner

# Separate multilingual corpus into language-specific files
cleaner = ComparableCorpusCleaner(
    languages=['en', 'hi', 'es', 'fr']
)

cleaner.clean_mixed_file(
    'multilingual_corpus.txt',
    './language_separated'
)
```

## Performance Tips

1. **Choose the Right Backend**:
   - Use `langid` for quick prototyping (no setup needed)
   - Use `glotlid` for production (best accuracy)
   - Use `fasttext` for large-scale processing (fast)

2. **Batch Processing**:
   - Use `identify_batch()` instead of looping `identify()`
   - Process files in chunks for large corpora

3. **Confidence Thresholds**:
   - Web-scraped data: 0.9+
   - General cleaning: 0.7-0.8
   - Lenient filtering: 0.5-0.6

4. **Caching**:
   - Reuse `LanguageIdentifier` instances
   - Load models once at application startup

## Troubleshooting

### GlotLID Installation
```bash
# If pip install glotlid fails
pip install --upgrade pip setuptools wheel
pip install glotlid

# Or install from source
git clone https://github.com/cisnlp/GlotLID.git
cd GlotLID
pip install -e .
```

### FastText Model Download
```bash
# Download FastText language identification model
export BASE_DIR="$HOME/nlp_resources"
mkdir -p "$BASE_DIR/models/fasttext"
cd "$BASE_DIR/models/fasttext"
wget https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
```

### Memory Issues
```python
# Process large files in chunks
def clean_large_file(input_path, output_path, chunk_size=10000):
    cleaner = CorpusCleaner(language='en')

    with open(input_path, 'r') as f_in, open(output_path, 'w') as f_out:
        chunk = []
        for line in f_in:
            chunk.append(line.strip())

            if len(chunk) >= chunk_size:
                cleaned = cleaner.clean(chunk)
                for text in cleaned:
                    f_out.write(text + '\n')
                chunk = []

        # Process remaining
        if chunk:
            cleaned = cleaner.clean(chunk)
            for text in cleaned:
                f_out.write(text + '\n')
```

## References

- **GlotLID**: https://github.com/cisnlp/GlotLID/
- **langid**: https://github.com/saffsd/langid.py
- **FastText**: https://fasttext.cc/docs/en/language-identification.html
- **Lingua**: https://github.com/pemistahl/lingua-py
