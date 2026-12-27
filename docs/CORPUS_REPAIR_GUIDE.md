# Parallel Corpus Repair Guide

This guide covers the parallel corpus repair features in BilingualEmbeddings, designed to fix heavily mixed-up, noisy, and misaligned parallel corpora.

## Overview

The `bilingual_embeddings.corpus_repair` package provides comprehensive tools to repair parallel corpora with various issues:

### Supported Problems

1. **Orientation Issues**:
   - Some files have source→target pairs
   - Some have target→source pairs
   - Mixed orientation within same file

2. **Delimiter Variations**:
   - Tab-separated pairs
   - Blank line-separated pairs
   - Pipe-separated (|||, ||)
   - Inconsistent delimiters

3. **Noise and Quality Issues**:
   - Too short or too long sentences
   - Extreme length mismatches
   - Duplicate pairs
   - Empty translations

4. **Alignment Problems**:
   - Missing translations
   - Wrong pairings (off-by-one, off-by-many)
   - Sentences paired with wrong translations

5. **Split/Join Issues**:
   - Sentences incorrectly joined together
   - Sentences incorrectly split apart
   - Cascading misalignment from splits/joins

### Key Features

- **Minimal Coupling**: Independent of langid module (uses dependency injection)
- **Customizable**: All parameters and models configurable
- **SOTA Models**: Supports LaBSE, LASER, sentence-transformers
- **Standard Output**: Generates SMT-style parallel files
- **Comprehensive**: Handles file-pair level and sentence-level issues

## Installation

### Basic Installation
```bash
pip install -e .
```

### With Corpus Repair Features
```bash
# Install with sentence-transformers (recommended)
pip install -e ".[corpus-repair]"

# Or install manually
pip install sentence-transformers
pip install laserembeddings  # For LASER model
```

### Similarity Models

| Model | Installation | Accuracy | Speed | Languages |
|-------|--------------|----------|-------|-----------|
| **LaBSE** | Built-in with sentence-transformers | Excellent | Fast | 100+ |
| **LASER** | `pip install laserembeddings` | Excellent | Moderate | 90+ |
| **Sentence-Transformers** | `pip install sentence-transformers` | Very Good | Very Fast | 50+ |

## Quick Start

### CLI Usage

```bash
# Single file (langid ON by default)
biembed-repair-corpus -i corpus.txt -s en -t hi

# Directory — auto-discovers and pairs files by base ID
biembed-repair-corpus -d ./corpora/ -s bho -t hin

# Dry run (show plan without executing)
biembed-repair-corpus -d ./corpora/ -s bho -t hin --dry-run -v

# Use LaBSE similarity on GPU
biembed-repair-corpus -i corpus.txt -s en -t hi -m labse --device cuda

# Merge multiple file pairs into single output
biembed-repair-corpus -d ./corpora/ -s bho -t hin --merge
```

### Python API Usage

```python
from bilingual_embeddings.corpus_repair import CorpusRepairPipeline, RepairConfig

# Create configuration
config = RepairConfig()
config.set('source_lang', 'en')
config.set('target_lang', 'hi')
config.set('similarity_model', 'labse')

# Initialize pipeline
pipeline = CorpusRepairPipeline(config)

# Repair from file
pipeline.repair_file(
    input_path='mixed_corpus.txt',
    output_source='corpus.en.txt',
    output_target='corpus.hi.txt'
)
```

### Command-Line Usage

```bash
python examples/repair_corpus.py \
    --input mixed_corpus.txt \
    --output ./repaired \
    --source-lang en \
    --target-lang hi \
    --model labse
```

## Configuration

### RepairConfig Options

```python
config = RepairConfig()

# Language settings
config.set('source_lang', 'en')
config.set('target_lang', 'hi')

# Delimiter handling
config.set('detect_delimiter', True)  # Auto-detect delimiter
config.set('target_delimiter', '\t')  # Output delimiter

# Orientation
config.set('detect_orientation', True)  # Detect source-target vs target-source
config.set('fix_orientation', True)    # Fix reversed pairs

# Noise removal
config.set('remove_noise', True)
config.set('min_length', 3)            # Minimum sentence length
config.set('max_length', 1000)         # Maximum sentence length
config.set('max_length_ratio', 3.0)    # Max source/target length ratio
config.set('remove_duplicates', True)

# Similarity matching
config.set('use_similarity_matching', True)
config.set('similarity_model', 'labse')  # labse, laser, sentence-transformers
config.set('similarity_threshold', 0.5)  # Minimum similarity for match
config.set('similarity_model_device', 'cpu')  # or 'cuda'

# Split/join correction
config.set('fix_splits', True)   # Fix incorrectly split sentences
config.set('fix_joins', True)    # Fix incorrectly joined sentences

# Missing translations
config.set('detect_missing', True)  # Detect missing translations
config.set('remove_missing', True)  # Remove pairs with missing translations

# Realignment
config.set('realign_pairs', True)      # Realign using similarity
config.set('realignment_window', 5)    # Search window size

# Language identification (optional)
from bilingual_embeddings.langid import LanguageIdentifier
identifier = LanguageIdentifier()
config.set('lang_identifier', identifier.identify)
```

## Pipeline Components

### 1. Orientation Detection

Detects whether pairs are in source→target or target→source order:

```python
from bilingual_embeddings.corpus_repair import OrientationDetector

detector = OrientationDetector(
    source_lang='en',
    target_lang='hi',
    lang_identifier=identifier.identify  # Optional
)

orientation = detector.detect_orientation(pairs)
# Returns: 'normal', 'reversed', 'mixed', or 'unknown'
```

### 2. Delimiter Detection

Automatically detects delimiter type:

```python
from bilingual_embeddings.corpus_repair import DelimiterDetector

detector = DelimiterDetector()

delimiter_info = detector.detect_delimiter('corpus.txt')
print(delimiter_info)
# {'type': 'tab', 'confidence': 0.95, 'pattern': '\t'}

# Normalize delimiters
detector.normalize_delimiter(
    input_path='input.txt',
    output_path='output.txt',
    target_delimiter='\t'
)
```

### 3. Noise Detection

Identifies various quality issues:

```python
from bilingual_embeddings.corpus_repair import NoiseDetector

detector = NoiseDetector(
    min_length=3,
    max_length=1000,
    max_length_ratio=3.0
)

noise_indices = detector.detect_noise(pairs)
# Returns dict with keys: 'too_short', 'too_long', 'length_mismatch', 'empty', 'duplicate'

# Detect missing translations
missing = detector.detect_missing_translations(pairs, lang_identifier)

# Detect split sentences
splits = detector.detect_split_sentences(source_sentences)

# Detect joined sentences
joins = detector.detect_joined_sentences(source_sentences)
```

### 4. Similarity Matching

Match sentences using state-of-the-art embeddings:

```python
from bilingual_embeddings.corpus_repair import SimilarityScorer, SentenceMatcher

# Initialize scorer
scorer = SimilarityScorer(
    model_type='labse',  # or 'laser', 'sentence-transformers'
    device='cpu'         # or 'cuda'
)

# Create matcher
matcher = SentenceMatcher(
    scorer=scorer,
    similarity_threshold=0.5
)

# Match sentences
matches = matcher.match_pairs(source_sentences, target_sentences)
# Returns: [(src_idx, tgt_idx, similarity), ...]

# Find best match for single sentence
best_idx, similarity = matcher.find_best_match(
    query_sentence="Hello world",
    candidate_sentences=target_candidates
)

# Realign pairs
realigned = matcher.realign_pairs(misaligned_pairs, window_size=5)
```

### 5. Correction

Fix detected issues:

```python
from bilingual_embeddings.corpus_repair import (
    PairCorrector,
    SentenceSplitter,
    SentenceJoiner
)

# Initialize corrector
corrector = PairCorrector(
    matcher=matcher,
    lang_identifier=identifier.identify
)

# Fix orientation
fixed = corrector.fix_orientation(pairs, orientation='reversed')

# Remove noise
cleaned = corrector.remove_noise(pairs, noise_indices)

# Fix splits and joins
corrected = corrector.fix_splits_and_joins(
    pairs,
    split_indices,
    joined_indices
)

# Realign with similarity
realigned = corrector.realign_with_matcher(source_sents, target_sents)
```

## Use Cases

### Case 1: Mixed Orientation

File has some source→target and some target→source pairs:

```python
config = RepairConfig()
config.set('detect_orientation', True)
config.set('fix_orientation', True)
config.set('lang_identifier', identifier.identify)  # Required for mixed

pipeline = CorpusRepairPipeline(config, lang_identifier=identifier.identify)
repaired = pipeline.repair(pairs)
```

### Case 2: Inconsistent Delimiters

Some pairs use tabs, others use blank lines:

```python
config = RepairConfig()
config.set('detect_delimiter', True)
config.set('target_delimiter', '\t')  # Standardize to tabs

pipeline = CorpusRepairPipeline(config)
pipeline.repair_file('input.txt', 'source.txt', 'target.txt')
```

### Case 3: Misaligned Pairs

Sentences are paired incorrectly:

```python
config = RepairConfig()
config.set('use_similarity_matching', True)
config.set('similarity_model', 'labse')
config.set('realign_pairs', True)

pipeline = CorpusRepairPipeline(config)
repaired = pipeline.repair(misaligned_pairs)
```

### Case 4: Split/Joined Sentences

Sentences incorrectly split or joined:

```python
config = RepairConfig()
config.set('fix_splits', True)
config.set('fix_joins', True)
config.set('use_similarity_matching', True)  # For realignment after fixing

pipeline = CorpusRepairPipeline(config)
repaired = pipeline.repair(problematic_pairs)
```

### Case 5: Comprehensive Repair

Multiple issues in corpus:

```python
config = RepairConfig()
# Enable all repair features
config.set('detect_orientation', True)
config.set('fix_orientation', True)
config.set('detect_delimiter', True)
config.set('remove_noise', True)
config.set('detect_missing', True)
config.set('remove_missing', True)
config.set('fix_splits', True)
config.set('fix_joins', True)
config.set('use_similarity_matching', True)
config.set('realign_pairs', True)
config.set('similarity_model', 'labse')

# Add language identifier for best results
from bilingual_embeddings.langid import LanguageIdentifier
identifier = LanguageIdentifier(backend='glotlid')

pipeline = CorpusRepairPipeline(config, lang_identifier=identifier.identify)

pipeline.repair_file(
    'messy_corpus.txt',
    'corpus.en.txt',
    'corpus.hi.txt'
)
```

## Output Format

### Standard SMT Format

The pipeline outputs standard SMT-style parallel files:

```
corpus.en.txt          (source file)
corpus.hi.txt          (target file)
```

Each file has:
- One sentence per line
- Same number of lines in both files
- Corresponding lines are translations

### Filename Convention

Supports language code suffixes with optional script:

```python
pipeline.get_filename_with_lang_code('corpus', 'hi', 'Deva')
# Returns: 'corpus.hi-Deva.txt'

pipeline.get_filename_with_lang_code('corpus', 'en')
# Returns: 'corpus.en.txt'
```

## Similarity Models

### LaBSE (Recommended)

Language-agnostic BERT Sentence Embedding - best for multilingual:

```python
scorer = SimilarityScorer(model_type='labse')
```

**Pros**: Excellent accuracy, supports 100+ languages, relatively fast
**Cons**: Requires transformers + torch

### LASER

Language-Agnostic SEntence Representations:

```python
scorer = SimilarityScorer(model_type='laser')
```

**Pros**: Very good accuracy, supports 93 languages
**Cons**: Requires separate installation

### Sentence-Transformers

General-purpose sentence embeddings:

```python
scorer = SimilarityScorer(
    model_type='sentence-transformers',
    model_name='paraphrase-multilingual-MiniLM-L12-v2'
)
```

**Pros**: Very fast, good accuracy, many model options
**Cons**: Fewer languages than LaBSE

## Performance Tips

### 1. GPU Acceleration

```python
config.set('similarity_model_device', 'cuda')  # Use GPU if available
```

### 2. Batch Processing

For very large corpora, process in chunks:

```python
def repair_large_corpus(input_path, output_source, output_target, chunk_size=10000):
    config = RepairConfig()
    pipeline = CorpusRepairPipeline(config)

    all_repaired = []

    with open(input_path, 'r') as f:
        chunk = []
        for line in f:
            chunk.append(line.strip())
            if len(chunk) >= chunk_size:
                pairs = parse_chunk(chunk)  # Your parsing logic
                repaired = pipeline.repair(pairs)
                all_repaired.extend(repaired)
                chunk = []

    pipeline.save_standard_format(all_repaired, output_source, output_target)
```

### 3. Model Selection

- For quick testing: Use sentence-transformers
- For production: Use LaBSE
- For maximum accuracy: Use LASER (but slower)

### 4. Similarity Threshold

Adjust based on language pair and corpus quality:

- High-quality corpus: 0.6-0.7
- Medium-quality: 0.5-0.6
- Noisy corpus: 0.4-0.5

## Statistics and Monitoring

The pipeline tracks detailed statistics:

```python
pipeline.repair_file('input.txt', 'source.txt', 'target.txt')

print(pipeline.stats)
# {
#     'initial_pairs': 1000,
#     'orientation': 'reversed',
#     'noise_detected': 50,
#     'after_noise_removal': 950,
#     'missing_translations': 20,
#     'after_missing_removal': 930,
#     'split_sentences': 15,
#     'joined_sentences': 10,
#     'after_split_join_fix': 935,
#     'after_realignment': 920,
#     'final_pairs': 920
# }

# Save statistics
pipeline.save_stats('repair_stats.json')
```

## Troubleshooting

### Issue: Slow Processing

**Solution**: Use GPU or lighter model:
```python
config.set('similarity_model_device', 'cuda')
# Or
config.set('similarity_model', 'sentence-transformers')
```

### Issue: Poor Matching Quality

**Solution**: Adjust threshold or use better model:
```python
config.set('similarity_threshold', 0.6)  # Stricter
config.set('similarity_model', 'labse')  # Better model
```

### Issue: Out of Memory

**Solution**: Process in smaller batches or use CPU:
```python
config.set('similarity_model_device', 'cpu')
# And/or process in chunks
```

### Issue: Language Detection Errors

**Solution**: Use better language identifier:
```python
from bilingual_embeddings.langid import LanguageIdentifier
identifier = LanguageIdentifier(backend='glotlid')  # Best accuracy
config.set('lang_identifier', identifier.identify)
```

## Repairing Closely Related Indic Language Corpora

### The Challenge: Language Confusion

Standard language identification tools (langid, GlotLID, FastText) struggle to distinguish closely related Indic languages that share:
- **Devanagari script**: Hindi, Maithili, Magahi, Bhojpuri all use Devanagari
- **Similar vocabulary**: 70-90% lexical overlap
- **Shared grammar patterns**: Similar verb forms and postpositions

This leads to:
- Both languages classified as "Hindi" (hi)
- Swapped source/target pairs undetected
- Blocks of wrong language in output

### Per-Line Orientation Fixing

The pipeline now supports per-line orientation detection that checks each sentence pair individually:

```python
config = RepairConfig()
config.set('source_lang', 'mai')
config.set('target_lang', 'hi')
config.set('fix_per_line_orientation', True)

# Use custom Indic language detector
from repair_all_corpora_with_langid import IndicLangDetector
indic_detector = IndicLangDetector()

pipeline = CorpusRepairPipeline(config, lang_identifier=indic_detector.identify)
repaired = pipeline.repair(pairs)
```

This enables the `fix_orientation` method with `'mixed'` mode to check and swap individual pairs where the languages are reversed.

### IndicLangDetector: Rule-Based Indic Language Detection

For closely related Indic languages, we provide a specialized rule-based detector that uses distinctive grammatical markers:

```python
class IndicLangDetector:
    """
    Rule-based detector for Hindi, Maithili, Magahi, and Bhojpuri.
    Uses distinctive verb endings, postpositions, and particles.
    """

    # Distinctive Maithili markers
    MAITHILI_MARKERS = [
        'अछि', 'छैक', 'छथि', 'छथिन', 'छलाह', 'छल', 'गेल', 'जायत',
        'होयत', 'रहल', 'भेल', 'देलक', 'लेलक', 'कएलक', 'केलक',
        'सँ', 'कऽ', 'केँ', 'नहि', 'तऽ', 'जखन',
        # ... more markers
    ]

    # Distinctive Hindi markers
    HINDI_MARKERS = [
        'है', 'हैं', 'था', 'थे', 'थी', 'थीं', 'हुआ', 'हुई', 'हुए',
        'गया', 'गई', 'गए', 'रहा', 'रही', 'रहे',
        'में', 'का', 'की', 'के', 'से', 'को', 'पर', 'और',
        'नहीं', 'अगर', 'लेकिन', 'क्योंकि',
        # ... more markers
    ]

    # Distinctive Magahi markers
    MAGAHI_MARKERS = [
        'हई', 'हय', 'हउ', 'हथ', 'हलई', 'गेलई', 'रहलई',
        'करलक', 'बोललक', 'देखलक', 'अइलक', 'गइलक',
        'बाटे', 'खातिर',
        # ... more markers
    ]

    # Distinctive Bhojpuri markers
    BHOJPURI_MARKERS = [
        'बा', 'बाड़े', 'बाड़ी', 'बानी', 'रहल', 'भइल',
        'गइल', 'करत', 'जात', 'आवत', 'जाला', 'आइल',
        'हमनी', 'रउआ',
        # ... more markers
    ]

    def identify(self, text):
        """Returns (language_code, confidence_score)"""
        # Count markers and return dominant language
```

### Repairing Bihari Language Corpora

For Hindi paired with Maithili, Magahi, or Bhojpuri, use the specialized repair script:

```bash
# Repair all three Bihari-Hindi parallel corpora
python repair_all_corpora_with_langid.py
```

This script:
1. Reads parallel files from `input/PV-BMM-Plain-Text/plain-text/{lang-pair}/`
2. Converts WX notation to Devanagari (if needed)
3. Detects and swaps incorrectly oriented pairs using `IndicLangDetector`
4. Outputs repaired corpora to `output/PV-BMM-Plain-Text/plain-text/{lang-pair}/`

**Supported language pairs:**
- `bho-hin`: Bhojpuri-Hindi
- `mag-hin`: Magahi-Hindi
- `mai-hin`: Maithili-Hindi

**Results from repair:**
| Corpus | Total Pairs | Swapped Pairs Fixed | Retention |
|--------|-------------|---------------------|-----------|
| Bhojpuri-Hindi | 2,355 | 328 | 100% |
| Magahi-Hindi | 1,811 | 0 | 99% |
| Maithili-Hindi | 9,053 | 65 | 100% |

### Custom Repair Script for Indic Languages

You can create a custom repair script:

```python
from pathlib import Path

class IndicLangDetector:
    """Rule-based detector for Indic languages."""

    MAITHILI_MARKERS = ['अछि', 'छैक', 'छथि', 'छल', 'गेल', 'भेल']
    HINDI_MARKERS = ['है', 'हैं', 'था', 'गया', 'रहा', 'किया']

    def identify(self, text):
        if not text:
            return ('unknown', 0.0)

        mai_count = sum(1 for m in self.MAITHILI_MARKERS if m in text)
        hi_count = sum(1 for m in self.HINDI_MARKERS if m in text)

        total = mai_count + hi_count
        if total == 0:
            return ('unknown', 0.0)

        if mai_count > hi_count:
            return ('mai', mai_count / total)
        else:
            return ('hi', hi_count / total)

def repair_indic_corpus(pairs, source_lang, target_lang):
    """Fix swapped pairs in Indic language corpus."""
    detector = IndicLangDetector()
    fixed_pairs = []
    swapped_count = 0

    for src, tgt in pairs:
        src_lang, src_conf = detector.identify(src)
        tgt_lang, tgt_conf = detector.identify(tgt)

        # If source has target language and target has source language
        src_is_target = src_lang == target_lang
        tgt_is_source = tgt_lang == source_lang

        if src_is_target and tgt_is_source and src_conf > 0.5 and tgt_conf > 0.5:
            fixed_pairs.append((tgt, src))  # Swap
            swapped_count += 1
        else:
            fixed_pairs.append((src, tgt))

    print(f"Fixed {swapped_count} swapped pairs")
    return fixed_pairs
```

## Advanced Topics

### Custom Similarity Function

Provide your own similarity scorer:

```python
class CustomScorer:
    def encode(self, texts):
        # Your encoding logic
        return embeddings

    def compute_similarity(self, text1, text2):
        # Your similarity logic
        return score

matcher = SentenceMatcher(scorer=CustomScorer())
```

### Integration with Lang ID Module

Minimal coupling - use dependency injection:

```python
from bilingual_embeddings.langid import LanguageIdentifier

# Create lang identifier
identifier = LanguageIdentifier(backend='glotlid')

# Inject into pipeline
pipeline = CorpusRepairPipeline(
    config,
    lang_identifier=identifier.identify  # Function reference
)
```

### Custom Repair Logic

Extend the corrector:

```python
from bilingual_embeddings.corpus_repair import PairCorrector

class MyCorrector(PairCorrector):
    def custom_fix(self, pairs):
        # Your custom repair logic
        return fixed_pairs
```

## Examples

The installed `biembed-repair-corpus` CLI covers all common repair workflows.
See [examples/repair_corpus.py](examples/repair_corpus.py) for a self-contained
script example using the Python API directly.

```bash
# CLI: repair a single file using LaBSE similarity
biembed-repair-corpus \
    --input messy_corpus.txt \
    --source-lang en \
    --target-lang hi \
    --model labse \
    --device cpu

# CLI: repair a directory of Indic language pairs, merge output
biembed-repair-corpus \
    --dir ./corpora/ \
    --source-lang bho \
    --target-lang hin \
    --merge --yes
```

## References

- **LaBSE**: https://huggingface.co/sentence-transformers/LaBSE
- **LASER**: https://github.com/facebookresearch/LASER
- **Sentence-Transformers**: https://www.sbert.net/
- **SMT Format**: Moses Statistical Machine Translation documentation

## Compare development predictions across platforms (Phase 5.5)

After privately extracting the MT notebook result archives into separate
folders, compare each model against the same model on the first host.

```bash
python -m biembed.corpus_repair.platform_audit nllb local/nllb colab/nllb kaggle/nllb lightning/nllb
python -m biembed.corpus_repair.platform_audit indictrans2 local/indictrans2 colab/indictrans2 kaggle/indictrans2 lightning/indictrans2
```

Use copy for the data transfer control. The audit verifies report and
prediction hashes and checks release, pending status, input hashes, decoding
options, selected weights, processing routes and ordered records. It prints
the reported scores, runtime details, alignment diagnostics and count of
predictions differing from the first run. Unsupported routes have no scores.
Keep native and proxy runs separate. A profile name alone cannot establish
GPU execution. Inspect device and detected host. Hashes check consistency,
so authenticate transferred archives separately. Use only trusted reports.
