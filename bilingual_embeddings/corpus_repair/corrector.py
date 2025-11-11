"""Correctors for fixing various corpus issues."""

from typing import List, Tuple, Dict, Any, Optional
import re
import logging


class SentenceSplitter:
    """Fix incorrectly joined sentences."""

    def __init__(self,
                 split_on_punctuation: bool = True,
                 max_split_length: int = 200):
        """
        Initialize sentence splitter.

        Args:
            split_on_punctuation: Split on sentence-ending punctuation
            max_split_length: Maximum length before forcing split
        """
        self.split_on_punctuation = split_on_punctuation
        self.max_split_length = max_split_length
        self.logger = logging.getLogger(__name__)

        # Sentence ending patterns for different scripts
        self.sentence_endings = [
            r'[.!?]+\s+',  # Latin scripts
            r'[।॥]+\s+',   # Devanagari
            r'[。！？]+\s*', # CJK
        ]

    def split_sentence(self, text: str) -> List[str]:
        """
        Split potentially joined sentences.

        Args:
            text: Input text

        Returns:
            List of split sentences
        """
        if not self.split_on_punctuation:
            return [text]

        # Try each sentence ending pattern
        for pattern in self.sentence_endings:
            parts = re.split(pattern, text)

            if len(parts) > 1:
                # Clean and filter
                sentences = [p.strip() for p in parts if p.strip()]

                # If we got meaningful splits, return
                if len(sentences) > 1:
                    return sentences

        # If no splits found but text is very long, force split
        if len(text) > self.max_split_length:
            mid = len(text) // 2
            return [text[:mid].strip(), text[mid:].strip()]

        return [text]

    def split_corpus(self, sentences: List[str]) -> List[str]:
        """
        Split all sentences in corpus.

        Args:
            sentences: List of sentences

        Returns:
            List with joined sentences split
        """
        result = []

        for sentence in sentences:
            result.extend(self.split_sentence(sentence))

        return result


class SentenceJoiner:
    """Fix incorrectly split sentences."""

    def __init__(self,
                 join_incomplete: bool = True,
                 max_join_count: int = 3):
        """
        Initialize sentence joiner.

        Args:
            join_incomplete: Join sentences that appear incomplete
            max_join_count: Maximum number of sentences to join together
        """
        self.join_incomplete = join_incomplete
        self.max_join_count = max_join_count
        self.logger = logging.getLogger(__name__)

    def should_join(self, current: str, next_sent: str) -> bool:
        """
        Determine if two sentences should be joined.

        Args:
            current: Current sentence
            next_sent: Next sentence

        Returns:
            True if sentences should be joined
        """
        if not current or not next_sent:
            return False

        # Check if current sentence ends properly
        if current[-1] in '.!?;:।॥。！？':
            return False

        # Check if next starts with lowercase (for languages with case)
        if next_sent[0].islower():
            return True

        # Check if current is very short (incomplete)
        if len(current.split()) < 3:
            return True

        return False

    def join_sentences(self, sentences: List[str]) -> List[str]:
        """
        Join sentences that appear to be incorrectly split.

        Args:
            sentences: List of sentences

        Returns:
            List with split sentences joined
        """
        if not sentences:
            return []

        result = []
        current = sentences[0]
        join_count = 0

        for i in range(1, len(sentences)):
            if self.should_join(current, sentences[i]) and join_count < self.max_join_count:
                current = current + ' ' + sentences[i]
                join_count += 1
            else:
                result.append(current)
                current = sentences[i]
                join_count = 0

        # Add last sentence
        result.append(current)

        return result


class PairCorrector:
    """Fix misaligned and problematic pairs."""

    def __init__(self,
                 matcher: Optional[Any] = None,
                 lang_identifier: Optional[Any] = None):
        """
        Initialize pair corrector.

        Args:
            matcher: SentenceMatcher instance
            lang_identifier: Language identification function
        """
        self.matcher = matcher
        self.lang_identifier = lang_identifier
        self.logger = logging.getLogger(__name__)

    def fix_orientation(self,
                        pairs: List[Tuple[str, str]],
                        orientation: str) -> List[Tuple[str, str]]:
        """
        Fix pair orientation.

        Args:
            pairs: List of pairs
            orientation: 'normal', 'reversed', or 'mixed'

        Returns:
            List of correctly oriented pairs
        """
        if orientation == 'normal':
            return pairs

        elif orientation == 'reversed':
            return [(tgt, src) for src, tgt in pairs]

        elif orientation == 'mixed':
            # Need lang_identifier to fix mixed orientation
            if not self.lang_identifier:
                self.logger.warning("Cannot fix mixed orientation without lang_identifier")
                return pairs

            fixed = []
            for src, tgt in pairs:
                src_lang, _ = self.lang_identifier(src)
                tgt_lang, _ = self.lang_identifier(tgt)

                # Determine correct order based on detected languages
                # This requires knowing expected source/target languages
                # For now, keep as is
                fixed.append((src, tgt))

            return fixed

        return pairs

    def remove_noise(self,
                     pairs: List[Tuple[str, str]],
                     noise_indices: Dict[str, List[int]]) -> List[Tuple[str, str]]:
        """
        Remove noisy pairs.

        Args:
            pairs: List of pairs
            noise_indices: Dictionary of noise type to indices

        Returns:
            Cleaned pairs
        """
        # Collect all noise indices
        all_noise = set()
        for indices in noise_indices.values():
            all_noise.update(indices)

        # Filter out noisy pairs
        cleaned = [pair for i, pair in enumerate(pairs) if i not in all_noise]

        self.logger.info(f"Removed {len(all_noise)} noisy pairs out of {len(pairs)}")

        return cleaned

    def fix_missing_translations(self,
                                  pairs: List[Tuple[str, str]],
                                  missing_indices: List[int]) -> List[Tuple[str, str]]:
        """
        Remove pairs with missing translations.

        Args:
            pairs: List of pairs
            missing_indices: Indices of pairs with missing translations

        Returns:
            Filtered pairs
        """
        missing_set = set(missing_indices)
        return [pair for i, pair in enumerate(pairs) if i not in missing_set]

    def fix_splits_and_joins(self,
                             pairs: List[Tuple[str, str]],
                             split_indices: Dict[int, List[int]],
                             joined_indices: List[int]) -> List[Tuple[str, str]]:
        """
        Fix incorrectly split or joined sentences.

        Args:
            pairs: List of pairs
            split_indices: Indices of split sentences
            joined_indices: Indices of joined sentences

        Returns:
            Corrected pairs
        """
        splitter = SentenceSplitter()
        joiner = SentenceJoiner()

        source_sentences = [src for src, _ in pairs]
        target_sentences = [tgt for _, tgt in pairs]

        # Fix joined sentences
        for idx in joined_indices:
            if idx < len(source_sentences):
                split_src = splitter.split_sentence(source_sentences[idx])
                if len(split_src) > 1:
                    source_sentences[idx] = split_src[0]
                    # Insert additional splits
                    for s in split_src[1:]:
                        source_sentences.insert(idx + 1, s)

            if idx < len(target_sentences):
                split_tgt = splitter.split_sentence(target_sentences[idx])
                if len(split_tgt) > 1:
                    target_sentences[idx] = split_tgt[0]
                    for s in split_tgt[1:]:
                        target_sentences.insert(idx + 1, s)

        # Fix split sentences
        source_sentences = joiner.join_sentences(source_sentences)
        target_sentences = joiner.join_sentences(target_sentences)

        # Realign if we have a matcher
        if self.matcher:
            matches = self.matcher.match_pairs(source_sentences, target_sentences)

            # Create new pairs based on matches
            corrected_pairs = []
            for src_idx, tgt_idx, _ in matches:
                corrected_pairs.append((source_sentences[src_idx], target_sentences[tgt_idx]))

            return corrected_pairs

        else:
            # Simple zip (may be misaligned)
            min_len = min(len(source_sentences), len(target_sentences))
            return list(zip(source_sentences[:min_len], target_sentences[:min_len]))

    def realign_with_matcher(self,
                             source_sentences: List[str],
                             target_sentences: List[str]) -> List[Tuple[str, str]]:
        """
        Realign using similarity matcher.

        Args:
            source_sentences: Source sentences
            target_sentences: Target sentences

        Returns:
            Realigned pairs
        """
        if not self.matcher:
            self.logger.warning("No matcher available for realignment")
            min_len = min(len(source_sentences), len(target_sentences))
            return list(zip(source_sentences[:min_len], target_sentences[:min_len]))

        matches = self.matcher.match_pairs(source_sentences, target_sentences)

        aligned_pairs = []
        for src_idx, tgt_idx, similarity in matches:
            aligned_pairs.append((source_sentences[src_idx], target_sentences[tgt_idx]))

        return aligned_pairs
