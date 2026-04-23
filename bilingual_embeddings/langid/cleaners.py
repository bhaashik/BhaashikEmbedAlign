"""Corpus cleaning utilities using language identification."""

from typing import List, Tuple, Optional, Dict, Any
import logging
from pathlib import Path

from bilingual_embeddings.langid.identifier import LanguageIdentifier
from bilingual_embeddings.langid.indic_markers import make_binary_detector


class IndicLangDetector:
    """Compatibility wrapper for the marker-based Indic binary detector.

    The tests only require a detector instance with an ``identify`` method
    that returns ``(language, confidence)``. Default to Hindi vs Maithili,
    which keeps the wrapper useful without adding a new model dependency.
    """

    def __init__(self, lang1: str = "hin", lang2: str = "mai"):
        self.lang1 = lang1
        self.lang2 = lang2
        self.detector = make_binary_detector(lang1, lang2)

    def identify(self, text: str):
        return self.detector.identify(text)

    def __call__(self, text: str):
        return self.identify(text)


class CorpusCleaner:
    """Clean monolingual corpus using language identification."""

    def __init__(self,
                 language: str,
                 identifier: Optional[LanguageIdentifier] = None,
                 min_confidence: float = 0.7,
                 min_length: int = 5,
                 max_length: int = 1000,
                 remove_duplicates: bool = True):
        """
        Initialize corpus cleaner.

        Args:
            language: Target language code
            identifier: Language identifier instance
            min_confidence: Minimum confidence threshold
            min_length: Minimum text length (characters)
            max_length: Maximum text length (characters)
            remove_duplicates: Remove duplicate entries
        """
        self.language = language
        self.identifier = identifier or LanguageIdentifier()
        self.min_confidence = min_confidence
        self.min_length = min_length
        self.max_length = max_length
        self.remove_duplicates = remove_duplicates
        self.logger = logging.getLogger(__name__)

        self.stats = {
            'total': 0,
            'kept': 0,
            'wrong_language': 0,
            'low_confidence': 0,
            'too_short': 0,
            'too_long': 0,
            'duplicates': 0
        }

    def clean(self, texts: List[str]) -> List[str]:
        """
        Clean corpus.

        Args:
            texts: List of texts

        Returns:
            List of cleaned texts
        """
        self.stats['total'] = len(texts)
        cleaned = []
        seen = set() if self.remove_duplicates else None

        for text in texts:
            # Length checks
            if len(text) < self.min_length:
                self.stats['too_short'] += 1
                continue

            if len(text) > self.max_length:
                self.stats['too_long'] += 1
                continue

            # Duplicate check
            if self.remove_duplicates:
                text_normalized = text.strip().lower()
                if text_normalized in seen:
                    self.stats['duplicates'] += 1
                    continue
                seen.add(text_normalized)

            # Language identification
            lang, conf = self.identifier.identify(text)

            if lang != self.language:
                self.stats['wrong_language'] += 1
                continue

            if conf < self.min_confidence:
                self.stats['low_confidence'] += 1
                continue

            cleaned.append(text)

        self.stats['kept'] = len(cleaned)
        self._log_stats()

        return cleaned

    def clean_file(self, input_path: str, output_path: str) -> None:
        """
        Clean corpus from file.

        Args:
            input_path: Input file path
            output_path: Output file path
        """
        # Read input
        with open(input_path, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]

        # Clean
        cleaned = self.clean(texts)

        # Write output
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            for text in cleaned:
                f.write(text + '\n')

        self.logger.info(f"Cleaned corpus saved to: {output_path}")

    def _log_stats(self) -> None:
        """Log cleaning statistics."""
        self.logger.info("Corpus cleaning statistics:")
        self.logger.info(f"  Total sentences: {self.stats['total']}")
        self.logger.info(f"  Kept: {self.stats['kept']} ({self.stats['kept']/self.stats['total']*100:.1f}%)")
        self.logger.info(f"  Removed - wrong language: {self.stats['wrong_language']}")
        self.logger.info(f"  Removed - low confidence: {self.stats['low_confidence']}")
        self.logger.info(f"  Removed - too short: {self.stats['too_short']}")
        self.logger.info(f"  Removed - too long: {self.stats['too_long']}")
        if self.remove_duplicates:
            self.logger.info(f"  Removed - duplicates: {self.stats['duplicates']}")

    def get_stats(self) -> Dict[str, int]:
        """Get cleaning statistics."""
        return self.stats.copy()


class ParallelCorpusCleaner:
    """Clean parallel corpus using language identification."""

    def __init__(self,
                 source_lang: str,
                 target_lang: str,
                 identifier: Optional[LanguageIdentifier] = None,
                 min_confidence: float = 0.7,
                 min_length: int = 5,
                 max_length: int = 1000,
                 max_length_ratio: float = 3.0,
                 remove_duplicates: bool = True):
        """
        Initialize parallel corpus cleaner.

        Args:
            source_lang: Source language code
            target_lang: Target language code
            identifier: Language identifier instance
            min_confidence: Minimum confidence threshold
            min_length: Minimum text length
            max_length: Maximum text length
            max_length_ratio: Maximum source/target length ratio
            remove_duplicates: Remove duplicate pairs
        """
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.identifier = identifier or LanguageIdentifier()
        self.min_confidence = min_confidence
        self.min_length = min_length
        self.max_length = max_length
        self.max_length_ratio = max_length_ratio
        self.remove_duplicates = remove_duplicates
        self.logger = logging.getLogger(__name__)

        self.stats = {
            'total': 0,
            'kept': 0,
            'wrong_source_lang': 0,
            'wrong_target_lang': 0,
            'low_confidence': 0,
            'length_mismatch': 0,
            'too_short': 0,
            'too_long': 0,
            'duplicates': 0
        }

    def clean(self, source_texts: List[str], target_texts: List[str]) -> Tuple[List[str], List[str]]:
        """
        Clean parallel corpus.

        Args:
            source_texts: List of source texts
            target_texts: List of target texts

        Returns:
            Tuple of (cleaned_source, cleaned_target)
        """
        if len(source_texts) != len(target_texts):
            raise ValueError("Source and target texts must have same length")

        self.stats['total'] = len(source_texts)
        cleaned_source = []
        cleaned_target = []
        seen = set() if self.remove_duplicates else None

        for src, tgt in zip(source_texts, target_texts):
            # Length checks
            if len(src) < self.min_length or len(tgt) < self.min_length:
                self.stats['too_short'] += 1
                continue

            if len(src) > self.max_length or len(tgt) > self.max_length:
                self.stats['too_long'] += 1
                continue

            # Length ratio check
            ratio = max(len(src), len(tgt)) / max(min(len(src), len(tgt)), 1)
            if ratio > self.max_length_ratio:
                self.stats['length_mismatch'] += 1
                continue

            # Duplicate check
            if self.remove_duplicates:
                pair_key = (src.strip().lower(), tgt.strip().lower())
                if pair_key in seen:
                    self.stats['duplicates'] += 1
                    continue
                seen.add(pair_key)

            # Language identification
            src_lang, src_conf = self.identifier.identify(src)
            tgt_lang, tgt_conf = self.identifier.identify(tgt)

            if src_lang != self.source_lang:
                self.stats['wrong_source_lang'] += 1
                continue

            if tgt_lang != self.target_lang:
                self.stats['wrong_target_lang'] += 1
                continue

            if src_conf < self.min_confidence or tgt_conf < self.min_confidence:
                self.stats['low_confidence'] += 1
                continue

            cleaned_source.append(src)
            cleaned_target.append(tgt)

        self.stats['kept'] = len(cleaned_source)
        self._log_stats()

        return cleaned_source, cleaned_target

    def clean_file(self,
                   source_input: str,
                   target_input: str,
                   source_output: str,
                   target_output: str) -> None:
        """
        Clean parallel corpus from files.

        Args:
            source_input: Source input file
            target_input: Target input file
            source_output: Source output file
            target_output: Target output file
        """
        # Read inputs
        with open(source_input, 'r', encoding='utf-8') as f:
            source_texts = [line.strip() for line in f if line.strip()]

        with open(target_input, 'r', encoding='utf-8') as f:
            target_texts = [line.strip() for line in f if line.strip()]

        # Clean
        cleaned_source, cleaned_target = self.clean(source_texts, target_texts)

        # Write outputs
        Path(source_output).parent.mkdir(parents=True, exist_ok=True)
        Path(target_output).parent.mkdir(parents=True, exist_ok=True)

        with open(source_output, 'w', encoding='utf-8') as f:
            for text in cleaned_source:
                f.write(text + '\n')

        with open(target_output, 'w', encoding='utf-8') as f:
            for text in cleaned_target:
                f.write(text + '\n')

        self.logger.info(f"Cleaned parallel corpus saved to: {source_output}, {target_output}")

    def _log_stats(self) -> None:
        """Log cleaning statistics."""
        self.logger.info("Parallel corpus cleaning statistics:")
        self.logger.info(f"  Total pairs: {self.stats['total']}")
        self.logger.info(f"  Kept: {self.stats['kept']} ({self.stats['kept']/self.stats['total']*100:.1f}%)")
        self.logger.info(f"  Removed - wrong source language: {self.stats['wrong_source_lang']}")
        self.logger.info(f"  Removed - wrong target language: {self.stats['wrong_target_lang']}")
        self.logger.info(f"  Removed - low confidence: {self.stats['low_confidence']}")
        self.logger.info(f"  Removed - length mismatch: {self.stats['length_mismatch']}")
        self.logger.info(f"  Removed - too short: {self.stats['too_short']}")
        self.logger.info(f"  Removed - too long: {self.stats['too_long']}")
        if self.remove_duplicates:
            self.logger.info(f"  Removed - duplicates: {self.stats['duplicates']}")

    def get_stats(self) -> Dict[str, int]:
        """Get cleaning statistics."""
        return self.stats.copy()


class ComparableCorpusCleaner:
    """Clean comparable corpus (mixed language documents)."""

    def __init__(self,
                 languages: List[str],
                 identifier: Optional[LanguageIdentifier] = None,
                 min_confidence: float = 0.7):
        """
        Initialize comparable corpus cleaner.

        Args:
            languages: List of expected language codes
            identifier: Language identifier instance
            min_confidence: Minimum confidence threshold
        """
        self.languages = languages
        self.identifier = identifier or LanguageIdentifier()
        self.min_confidence = min_confidence
        self.logger = logging.getLogger(__name__)

    def separate_by_language(self, texts: List[str]) -> Dict[str, List[str]]:
        """
        Separate texts by detected language.

        Args:
            texts: List of texts

        Returns:
            Dictionary mapping language codes to lists of texts
        """
        results = {lang: [] for lang in self.languages}
        results['unknown'] = []

        for text in texts:
            lang, conf = self.identifier.identify(text)

            if conf >= self.min_confidence and lang in self.languages:
                results[lang].append(text)
            else:
                results['unknown'].append(text)

        # Log statistics
        self.logger.info("Language separation statistics:")
        for lang, texts_list in results.items():
            self.logger.info(f"  {lang}: {len(texts_list)} texts")

        return results

    def clean_mixed_file(self, input_path: str, output_dir: str) -> Dict[str, str]:
        """
        Clean mixed-language file and separate by language.

        Args:
            input_path: Input file path
            output_dir: Output directory

        Returns:
            Dictionary mapping language codes to output file paths
        """
        # Read input
        with open(input_path, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]

        # Separate by language
        separated = self.separate_by_language(texts)

        # Write outputs
        output_paths = {}
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        for lang, lang_texts in separated.items():
            if lang_texts:
                file_path = output_path / f"{lang}.txt"

                with open(file_path, 'w', encoding='utf-8') as f:
                    for text in lang_texts:
                        f.write(text + '\n')

                output_paths[lang] = str(file_path)
                self.logger.info(f"Saved {len(lang_texts)} {lang} texts to: {file_path}")

        return output_paths
