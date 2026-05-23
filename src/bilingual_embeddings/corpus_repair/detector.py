"""Detectors for identifying corpus structure and issues."""

from typing import List, Tuple, Dict, Any, Optional, Callable
from collections import Counter
import re
import logging
import numpy as np


class OrientationDetector:
    """Detect if pairs are source-target or target-source oriented."""

    def __init__(self,
                 source_lang: str,
                 target_lang: str,
                 lang_identifier: Optional[Callable] = None,
                 confidence_threshold: float = 0.7):
        """
        Initialize orientation detector.

        Args:
            source_lang: Expected source language code
            target_lang: Expected target language code
            lang_identifier: Language identification function (text -> (lang, conf))
            confidence_threshold: Minimum confidence for language detection
        """
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.lang_identifier = lang_identifier
        self.confidence_threshold = confidence_threshold
        self.logger = logging.getLogger(__name__)

    def detect_orientation(self,
                           pairs: List[Tuple[str, str]],
                           sample_size: int = 100) -> str:
        """
        Detect pair orientation.

        Args:
            pairs: List of (text1, text2) pairs
            sample_size: Number of pairs to sample

        Returns:
            'normal' if pairs are (source, target)
            'reversed' if pairs are (target, source)
            'mixed' if inconsistent orientation detected
        """
        if not self.lang_identifier:
            self.logger.warning("No language identifier provided, cannot detect orientation")
            return 'unknown'

        # Sample pairs
        sample = pairs[:min(sample_size, len(pairs))]

        normal_count = 0
        reversed_count = 0

        for text1, text2 in sample:
            lang1, conf1 = self.lang_identifier(text1)
            lang2, conf2 = self.lang_identifier(text2)

            if conf1 >= self.confidence_threshold and conf2 >= self.confidence_threshold:
                if lang1 == self.source_lang and lang2 == self.target_lang:
                    normal_count += 1
                elif lang1 == self.target_lang and lang2 == self.source_lang:
                    reversed_count += 1

        total_detected = normal_count + reversed_count
        if total_detected == 0:
            return 'unknown'

        normal_ratio = normal_count / total_detected
        reversed_ratio = reversed_count / total_detected

        if normal_ratio > 0.8:
            return 'normal'
        elif reversed_ratio > 0.8:
            return 'reversed'
        else:
            return 'mixed'

    def detect_file_orientation(self, file_path: str) -> str:
        """
        Detect orientation from file.

        Args:
            file_path: Path to parallel corpus file

        Returns:
            Orientation type
        """
        pairs = self._load_pairs_from_file(file_path)
        return self.detect_orientation(pairs)

    def _load_pairs_from_file(self, file_path: str, max_pairs: int = 100) -> List[Tuple[str, str]]:
        """Load pairs from file for sampling."""
        pairs = []

        with open(file_path, 'r', encoding='utf-8') as f:
            lines = []
            for line in f:
                line = line.strip()
                if line:
                    lines.append(line)

                if len(lines) == 2:
                    pairs.append((lines[0], lines[1]))
                    lines = []

                if len(pairs) >= max_pairs:
                    break

        return pairs


class DelimiterDetector:
    """Detect delimiter patterns in corpus files."""

    def __init__(self):
        """Initialize delimiter detector."""
        self.logger = logging.getLogger(__name__)

    def detect_delimiter(self, file_path: str, sample_size: int = 1000) -> Dict[str, Any]:
        """
        Detect delimiter pattern in file.

        Args:
            file_path: Path to corpus file
            sample_size: Number of lines to sample

        Returns:
            Dictionary with delimiter information
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = [f.readline() for _ in range(sample_size)]

        # Check for tab-separated
        tab_count = sum(1 for line in lines if '\t' in line and line.strip())

        # Check for blank line separation
        blank_count = sum(1 for line in lines if not line.strip())

        # Check for other common separators
        pipe_count = sum(1 for line in lines if '|||' in line and line.strip())
        double_pipe_count = sum(1 for line in lines if '||' in line and line.strip())

        non_blank = len([l for l in lines if l.strip()])

        delimiter_info = {
            'type': 'unknown',
            'confidence': 0.0,
            'pattern': None
        }

        # Determine most likely delimiter
        if tab_count > non_blank * 0.8:
            delimiter_info['type'] = 'tab'
            delimiter_info['confidence'] = tab_count / max(non_blank, 1)
            delimiter_info['pattern'] = '\t'

        elif pipe_count > non_blank * 0.8:
            delimiter_info['type'] = 'triple_pipe'
            delimiter_info['confidence'] = pipe_count / max(non_blank, 1)
            delimiter_info['pattern'] = '|||'

        elif double_pipe_count > non_blank * 0.8:
            delimiter_info['type'] = 'double_pipe'
            delimiter_info['confidence'] = double_pipe_count / max(non_blank, 1)
            delimiter_info['pattern'] = '||'

        elif blank_count > len(lines) * 0.3:
            delimiter_info['type'] = 'blank_line'
            delimiter_info['confidence'] = blank_count / len(lines)
            delimiter_info['pattern'] = '\n'

        return delimiter_info

    def normalize_delimiter(self,
                            input_path: str,
                            output_path: str,
                            target_delimiter: str = '\t') -> None:
        """
        Normalize delimiters in file.

        Args:
            input_path: Input file path
            output_path: Output file path
            target_delimiter: Target delimiter (default: tab)
        """
        delimiter_info = self.detect_delimiter(input_path)

        with open(input_path, 'r', encoding='utf-8') as f_in, \
             open(output_path, 'w', encoding='utf-8') as f_out:

            if delimiter_info['type'] == 'blank_line':
                # Read pairs separated by blank lines
                current_pair = []

                for line in f_in:
                    line = line.strip()

                    if line:
                        current_pair.append(line)

                    if len(current_pair) == 2:
                        f_out.write(target_delimiter.join(current_pair) + '\n')
                        current_pair = []

            elif delimiter_info['pattern']:
                # Replace delimiter
                for line in f_in:
                    line = line.strip()
                    if line:
                        parts = line.split(delimiter_info['pattern'])
                        if len(parts) >= 2:
                            f_out.write(target_delimiter.join(parts[:2]) + '\n')


class NoiseDetector:
    """Detect various types of noise in parallel corpus."""

    def __init__(self,
                 min_length: int = 3,
                 max_length: int = 1000,
                 max_length_ratio: float = 3.0):
        """
        Initialize noise detector.

        Args:
            min_length: Minimum sentence length (characters)
            max_length: Maximum sentence length
            max_length_ratio: Maximum source/target length ratio
        """
        self.min_length = min_length
        self.max_length = max_length
        self.max_length_ratio = max_length_ratio
        self.logger = logging.getLogger(__name__)

    def detect_noise(self, pairs: List[Tuple[str, str]]) -> Dict[str, List[int]]:
        """
        Detect noise in parallel pairs.

        Args:
            pairs: List of (source, target) pairs

        Returns:
            Dictionary mapping noise types to indices
        """
        noise_indices = {
            'too_short': [],
            'too_long': [],
            'length_mismatch': [],
            'empty': [],
            'duplicate': []
        }

        seen = set()

        for i, (src, tgt) in enumerate(pairs):
            # Check for empty
            if not src.strip() or not tgt.strip():
                noise_indices['empty'].append(i)
                continue

            # Check length
            if len(src) < self.min_length or len(tgt) < self.min_length:
                noise_indices['too_short'].append(i)

            if len(src) > self.max_length or len(tgt) > self.max_length:
                noise_indices['too_long'].append(i)

            # Check length ratio
            ratio = max(len(src), len(tgt)) / max(min(len(src), len(tgt)), 1)
            if ratio > self.max_length_ratio:
                noise_indices['length_mismatch'].append(i)

            # Check for duplicates
            pair_key = (src.strip().lower(), tgt.strip().lower())
            if pair_key in seen:
                noise_indices['duplicate'].append(i)
            seen.add(pair_key)

        return noise_indices

    def detect_missing_translations(self,
                                     pairs: List[Tuple[str, str]],
                                     lang_identifier: Optional[Callable] = None) -> List[int]:
        """
        Detect pairs where one side might be missing translation.

        Args:
            pairs: List of (source, target) pairs
            lang_identifier: Language identification function

        Returns:
            List of indices with potential missing translations
        """
        if not lang_identifier:
            return []

        missing_indices = []

        for i, (src, tgt) in enumerate(pairs):
            src_lang, src_conf = lang_identifier(src)
            tgt_lang, tgt_conf = lang_identifier(tgt)

            # If both detected as same language, might be missing translation
            if src_lang == tgt_lang and src_conf > 0.7 and tgt_conf > 0.7:
                missing_indices.append(i)

        return missing_indices

    def detect_split_sentences(self, texts: List[str]) -> Dict[int, List[int]]:
        """
        Detect sentences that might have been incorrectly split.

        Args:
            texts: List of sentences

        Returns:
            Dictionary mapping sentence index to potential continuation indices
        """
        split_candidates = {}

        for i in range(len(texts) - 1):
            current = texts[i].strip()
            next_text = texts[i + 1].strip()

            # Heuristics for split detection
            if current and next_text:
                # Current ends without proper punctuation
                if not current[-1] in '.!?;:।॥':
                    # Next starts with lowercase (for languages that use case)
                    if next_text[0].islower():
                        if i not in split_candidates:
                            split_candidates[i] = []
                        split_candidates[i].append(i + 1)

        return split_candidates

    def detect_joined_sentences(self, texts: List[str]) -> List[int]:
        """
        Detect sentences that might be multiple sentences joined.

        Args:
            texts: List of sentences

        Returns:
            List of indices with potential joined sentences
        """
        joined_indices = []

        for i, text in enumerate(texts):
            # Count sentence-ending punctuation
            punct_count = sum(text.count(p) for p in '.!?।॥')

            # If multiple sentence endings, might be joined
            if punct_count > 1:
                joined_indices.append(i)

        return joined_indices
