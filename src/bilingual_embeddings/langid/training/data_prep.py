"""
Data Preparation for Language ID Training

Utilities for collecting, preparing, and formatting training data for
language identification models.
"""

import os
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set
from collections import Counter, defaultdict
import random


class LanguageIDDataPreparer:
    """
    Prepare training data for language identification models.

    Handles:
    - Data collection from various sources
    - Cleaning and normalization
    - Train/dev/test splitting
    - Format conversion for different backends
    - Data augmentation
    """

    def __init__(
        self,
        min_length: int = 10,
        max_length: int = 1000,
        clean_text: bool = True,
        lowercase: bool = False
    ):
        """
        Initialize data preparer.

        Args:
            min_length: Minimum text length in characters
            max_length: Maximum text length in characters
            clean_text: Whether to clean and normalize text
            lowercase: Whether to lowercase text
        """
        self.min_length = min_length
        self.max_length = max_length
        self.clean_text = clean_text
        self.lowercase = lowercase

        self.data = defaultdict(list)  # language -> list of texts
        self.stats = Counter()  # language -> count

    def clean_text_sample(self, text: str) -> str:
        """
        Clean a text sample.

        Args:
            text: Input text

        Returns:
            Cleaned text
        """
        if not text:
            return ""

        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        # Remove control characters
        text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\t')

        if self.lowercase:
            text = text.lower()

        return text

    def is_valid_sample(self, text: str) -> bool:
        """
        Check if a text sample is valid for training.

        Args:
            text: Text to validate

        Returns:
            True if valid, False otherwise
        """
        if not text or not text.strip():
            return False

        text_len = len(text)
        if text_len < self.min_length or text_len > self.max_length:
            return False

        # Check for sufficient variety (not all same character)
        unique_chars = len(set(text))
        if unique_chars < 3:
            return False

        return True

    def add_samples(
        self,
        language: str,
        texts: List[str],
        validate: bool = True
    ) -> int:
        """
        Add training samples for a language.

        Args:
            language: Language code (e.g., 'en', 'hi', 'es')
            texts: List of text samples
            validate: Whether to validate samples

        Returns:
            Number of valid samples added
        """
        added = 0
        for text in texts:
            if self.clean_text:
                text = self.clean_text_sample(text)

            if not validate or self.is_valid_sample(text):
                self.data[language].append(text)
                self.stats[language] += 1
                added += 1

        return added

    def add_from_file(
        self,
        language: str,
        file_path: str,
        encoding: str = 'utf-8',
        max_samples: Optional[int] = None
    ) -> int:
        """
        Add samples from a text file (one sample per line).

        Args:
            language: Language code
            file_path: Path to text file
            encoding: File encoding
            max_samples: Maximum number of samples to read

        Returns:
            Number of samples added
        """
        texts = []
        with open(file_path, 'r', encoding=encoding) as f:
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break
                line = line.strip()
                if line:
                    texts.append(line)

        return self.add_samples(language, texts)

    def add_from_directory(
        self,
        data_dir: str,
        pattern: str = "*.txt",
        language_from_filename: bool = True,
        max_samples_per_file: Optional[int] = None
    ) -> Dict[str, int]:
        """
        Add samples from a directory of text files.

        Args:
            data_dir: Directory containing language data
            pattern: File pattern to match
            language_from_filename: Extract language code from filename
                                   (expects format: lang_code.txt or lang_code_*.txt)
            max_samples_per_file: Max samples per file

        Returns:
            Dictionary of language -> count
        """
        data_path = Path(data_dir)
        counts = {}

        for file_path in data_path.glob(pattern):
            if language_from_filename:
                # Extract language code from filename
                lang = file_path.stem.split('_')[0].split('.')[0]
            else:
                # Use parent directory name as language code
                lang = file_path.parent.name

            count = self.add_from_file(
                lang,
                str(file_path),
                max_samples=max_samples_per_file
            )
            counts[lang] = counts.get(lang, 0) + count

        return counts

    def balance_data(
        self,
        target_samples: Optional[int] = None,
        method: str = 'undersample'
    ):
        """
        Balance the dataset across languages.

        Args:
            target_samples: Target number of samples per language
                          (if None, uses minimum language count)
            method: 'undersample' or 'oversample'
        """
        if not self.data:
            return

        if target_samples is None:
            target_samples = min(len(samples) for samples in self.data.values())

        for lang in self.data:
            current_count = len(self.data[lang])

            if method == 'undersample':
                if current_count > target_samples:
                    # Randomly sample
                    self.data[lang] = random.sample(self.data[lang], target_samples)

            elif method == 'oversample':
                if current_count < target_samples:
                    # Oversample by repeating
                    num_repeats = (target_samples // current_count) + 1
                    oversampled = self.data[lang] * num_repeats
                    self.data[lang] = random.sample(oversampled, target_samples)

        # Update stats
        for lang in self.data:
            self.stats[lang] = len(self.data[lang])

    def split_data(
        self,
        train_ratio: float = 0.8,
        dev_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42
    ) -> Tuple[Dict, Dict, Dict]:
        """
        Split data into train/dev/test sets.

        Args:
            train_ratio: Proportion for training
            dev_ratio: Proportion for development
            test_ratio: Proportion for testing
            seed: Random seed

        Returns:
            Tuple of (train_data, dev_data, test_data) dictionaries
        """
        random.seed(seed)

        train_data = {}
        dev_data = {}
        test_data = {}

        for lang, texts in self.data.items():
            # Shuffle
            shuffled = texts.copy()
            random.shuffle(shuffled)

            # Split
            n = len(shuffled)
            train_end = int(n * train_ratio)
            dev_end = train_end + int(n * dev_ratio)

            train_data[lang] = shuffled[:train_end]
            dev_data[lang] = shuffled[train_end:dev_end]
            test_data[lang] = shuffled[dev_end:]

        return train_data, dev_data, test_data

    def save_fasttext_format(
        self,
        output_file: str,
        data: Optional[Dict[str, List[str]]] = None,
        label_prefix: str = '__label__'
    ):
        """
        Save data in FastText format.

        Format: __label__<lang> <text>

        Args:
            output_file: Output file path
            data: Data to save (if None, uses self.data)
            label_prefix: Label prefix (default: __label__)
        """
        if data is None:
            data = self.data

        with open(output_file, 'w', encoding='utf-8') as f:
            for lang, texts in data.items():
                for text in texts:
                    # FastText format: one line per sample
                    # Replace newlines in text with spaces
                    text_clean = text.replace('\n', ' ').replace('\r', ' ')
                    f.write(f"{label_prefix}{lang} {text_clean}\n")

    def save_jsonl_format(
        self,
        output_file: str,
        data: Optional[Dict[str, List[str]]] = None
    ):
        """
        Save data in JSONL format.

        Args:
            output_file: Output file path
            data: Data to save (if None, uses self.data)
        """
        import json

        if data is None:
            data = self.data

        with open(output_file, 'w', encoding='utf-8') as f:
            for lang, texts in data.items():
                for text in texts:
                    record = {'language': lang, 'text': text}
                    f.write(json.dumps(record, ensure_ascii=False) + '\n')

    def get_statistics(self) -> Dict:
        """
        Get dataset statistics.

        Returns:
            Dictionary with statistics
        """
        stats = {
            'total_samples': sum(self.stats.values()),
            'num_languages': len(self.data),
            'languages': dict(self.stats),
            'min_samples': min(self.stats.values()) if self.stats else 0,
            'max_samples': max(self.stats.values()) if self.stats else 0,
            'avg_samples': sum(self.stats.values()) / len(self.stats) if self.stats else 0
        }

        # Calculate average text length per language
        avg_lengths = {}
        for lang, texts in self.data.items():
            if texts:
                avg_lengths[lang] = sum(len(t) for t in texts) / len(texts)
        stats['avg_text_length'] = avg_lengths

        return stats

    def print_statistics(self):
        """Print dataset statistics."""
        stats = self.get_statistics()

        print("="*70)
        print("Language ID Training Data Statistics")
        print("="*70)
        print(f"Total samples: {stats['total_samples']}")
        print(f"Number of languages: {stats['num_languages']}")
        print(f"Min samples per language: {stats['min_samples']}")
        print(f"Max samples per language: {stats['max_samples']}")
        print(f"Avg samples per language: {stats['avg_samples']:.1f}")
        print("\nPer-language breakdown:")
        print(f"{'Language':<15} {'Samples':<10} {'Avg Length':<12}")
        print("-"*70)
        for lang in sorted(stats['languages'].keys()):
            count = stats['languages'][lang]
            avg_len = stats['avg_text_length'].get(lang, 0)
            print(f"{lang:<15} {count:<10} {avg_len:<12.1f}")


class CorpusCollector:
    """
    Collect training corpora from various sources.

    Supports:
    - Wikipedia dumps
    - Common Crawl
    - OSCAR corpus
    - Leipzig Corpora
    - Custom corpora
    """

    def __init__(self, output_dir: str = './langid_data'):
        """
        Initialize corpus collector.

        Args:
            output_dir: Directory to save collected data
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def collect_from_parallel_corpus(
        self,
        parallel_file: str,
        src_lang: str,
        tgt_lang: str,
        delimiter: str = '\t',
        max_samples: Optional[int] = None
    ) -> Tuple[List[str], List[str]]:
        """
        Extract monolingual data from parallel corpus.

        Args:
            parallel_file: Path to parallel corpus
            src_lang: Source language code
            tgt_lang: Target language code
            delimiter: Delimiter between source and target
            max_samples: Maximum samples to extract

        Returns:
            Tuple of (source_texts, target_texts)
        """
        src_texts = []
        tgt_texts = []

        with open(parallel_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break

                parts = line.strip().split(delimiter)
                if len(parts) >= 2:
                    src_texts.append(parts[0].strip())
                    tgt_texts.append(parts[1].strip())

        # Save to output directory
        self._save_texts(src_lang, src_texts)
        self._save_texts(tgt_lang, tgt_texts)

        return src_texts, tgt_texts

    def collect_from_monolingual_corpus(
        self,
        corpus_file: str,
        language: str,
        sentence_per_line: bool = True,
        max_samples: Optional[int] = None
    ) -> List[str]:
        """
        Collect data from monolingual corpus.

        Args:
            corpus_file: Path to corpus file
            language: Language code
            sentence_per_line: Whether each line is a sentence
            max_samples: Maximum samples to collect

        Returns:
            List of texts
        """
        texts = []

        with open(corpus_file, 'r', encoding='utf-8') as f:
            if sentence_per_line:
                for i, line in enumerate(f):
                    if max_samples and i >= max_samples:
                        break
                    line = line.strip()
                    if line:
                        texts.append(line)
            else:
                # Read entire file and split by paragraphs
                content = f.read()
                paragraphs = content.split('\n\n')
                texts = [p.strip() for p in paragraphs if p.strip()]
                if max_samples:
                    texts = texts[:max_samples]

        self._save_texts(language, texts)
        return texts

    def _save_texts(self, language: str, texts: List[str]):
        """Save texts to output directory."""
        output_file = self.output_dir / f"{language}.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            for text in texts:
                f.write(text + '\n')

    def create_sentence_samples(
        self,
        texts: List[str],
        min_sentences: int = 1,
        max_sentences: int = 5,
        samples_per_text: int = 3
    ) -> List[str]:
        """
        Create samples by combining random sentences.

        Useful for creating varied-length training samples.

        Args:
            texts: List of texts (can be sentences or paragraphs)
            min_sentences: Minimum sentences per sample
            max_sentences: Maximum sentences per sample
            samples_per_text: Number of samples to create per text

        Returns:
            List of combined samples
        """
        samples = []

        for text in texts:
            # Split into sentences (simple split on . ! ?)
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]

            if not sentences:
                continue

            for _ in range(samples_per_text):
                num_sent = random.randint(min_sentences, min(max_sentences, len(sentences)))
                if num_sent > 0:
                    start_idx = random.randint(0, max(0, len(sentences) - num_sent))
                    sample = ' '.join(sentences[start_idx:start_idx + num_sent])
                    samples.append(sample)

        return samples

    def augment_with_n_grams(
        self,
        texts: List[str],
        min_words: int = 3,
        max_words: int = 20,
        num_samples: int = 100
    ) -> List[str]:
        """
        Create augmented samples using word n-grams.

        Args:
            texts: Source texts
            min_words: Minimum words per sample
            max_words: Maximum words per sample
            num_samples: Number of samples to generate

        Returns:
            List of augmented samples
        """
        samples = []

        for _ in range(num_samples):
            # Pick random text
            text = random.choice(texts)
            words = text.split()

            if len(words) < min_words:
                continue

            # Extract random n-gram
            n = random.randint(min_words, min(max_words, len(words)))
            start = random.randint(0, max(0, len(words) - n))
            sample = ' '.join(words[start:start + n])
            samples.append(sample)

        return samples
