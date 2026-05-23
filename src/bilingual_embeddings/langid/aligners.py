"""Language-based corpus alignment utilities."""

from typing import List, Tuple, Optional, Dict, Any
import logging
from collections import defaultdict

from bilingual_embeddings.langid.identifier import LanguageIdentifier


class LanguageBasedAligner:
    """Align mixed-up parallel corpus using language identification."""

    def __init__(self,
                 source_lang: str,
                 target_lang: str,
                 identifier: Optional[LanguageIdentifier] = None,
                 min_confidence: float = 0.7):
        """
        Initialize language-based aligner.

        Args:
            source_lang: Source language code
            target_lang: Target language code
            identifier: Language identifier instance
            min_confidence: Minimum confidence threshold
        """
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.identifier = identifier or LanguageIdentifier()
        self.min_confidence = min_confidence
        self.logger = logging.getLogger(__name__)

    def align_mixed_corpus(self, texts: List[str]) -> Tuple[List[str], List[str]]:
        """
        Align mixed corpus where source and target sentences are interspersed.

        Args:
            texts: List of mixed texts

        Returns:
            Tuple of (source_texts, target_texts)
        """
        source_texts = []
        target_texts = []
        unaligned = []

        for text in texts:
            lang, conf = self.identifier.identify(text)

            if conf >= self.min_confidence:
                if lang == self.source_lang:
                    source_texts.append(text)
                elif lang == self.target_lang:
                    target_texts.append(text)
                else:
                    unaligned.append(text)
            else:
                unaligned.append(text)

        self.logger.info(f"Aligned corpus:")
        self.logger.info(f"  Source ({self.source_lang}): {len(source_texts)}")
        self.logger.info(f"  Target ({self.target_lang}): {len(target_texts)}")
        self.logger.info(f"  Unaligned: {len(unaligned)}")

        return source_texts, target_texts

    def align_interleaved_corpus(self,
                                  texts: List[str],
                                  pattern: str = 'alternating') -> Tuple[List[str], List[str]]:
        """
        Align corpus with specific interleaving pattern.

        Args:
            texts: List of texts
            pattern: Pattern type ('alternating', 'blocks', 'auto')

        Returns:
            Tuple of (source_texts, target_texts)
        """
        if pattern == 'alternating':
            return self._align_alternating(texts)
        elif pattern == 'blocks':
            return self._align_blocks(texts)
        elif pattern == 'auto':
            return self.align_mixed_corpus(texts)
        else:
            raise ValueError(f"Unknown pattern: {pattern}")

    def _align_alternating(self, texts: List[str]) -> Tuple[List[str], List[str]]:
        """Align alternating source-target pairs."""
        source_texts = []
        target_texts = []

        i = 0
        while i < len(texts) - 1:
            src_lang, src_conf = self.identifier.identify(texts[i])
            tgt_lang, tgt_conf = self.identifier.identify(texts[i + 1])

            # Check if it's a valid pair
            if (src_conf >= self.min_confidence and
                tgt_conf >= self.min_confidence):

                if src_lang == self.source_lang and tgt_lang == self.target_lang:
                    source_texts.append(texts[i])
                    target_texts.append(texts[i + 1])
                    i += 2
                elif src_lang == self.target_lang and tgt_lang == self.source_lang:
                    # Reversed order
                    source_texts.append(texts[i + 1])
                    target_texts.append(texts[i])
                    i += 2
                else:
                    i += 1
            else:
                i += 1

        self.logger.info(f"Aligned {len(source_texts)} alternating pairs")
        return source_texts, target_texts

    def _align_blocks(self, texts: List[str]) -> Tuple[List[str], List[str]]:
        """Align block-based corpus (consecutive sentences of same language)."""
        # Group by language
        blocks = []
        current_lang = None
        current_block = []

        for text in texts:
            lang, conf = self.identifier.identify(text)

            if conf >= self.min_confidence:
                if lang != current_lang:
                    if current_block:
                        blocks.append((current_lang, current_block))
                    current_lang = lang
                    current_block = [text]
                else:
                    current_block.append(text)
            else:
                # Low confidence, end current block
                if current_block:
                    blocks.append((current_lang, current_block))
                current_lang = None
                current_block = []

        # Add last block
        if current_block:
            blocks.append((current_lang, current_block))

        # Extract source and target blocks
        source_texts = []
        target_texts = []

        for lang, block in blocks:
            if lang == self.source_lang:
                source_texts.extend(block)
            elif lang == self.target_lang:
                target_texts.extend(block)

        self.logger.info(f"Extracted {len(blocks)} blocks")
        self.logger.info(f"  Source: {len(source_texts)} sentences")
        self.logger.info(f"  Target: {len(target_texts)} sentences")

        return source_texts, target_texts


class SentenceAligner:
    """Align parallel sentences using language ID and heuristics."""

    def __init__(self,
                 source_lang: str,
                 target_lang: str,
                 identifier: Optional[LanguageIdentifier] = None,
                 similarity_threshold: float = 0.3):
        """
        Initialize sentence aligner.

        Args:
            source_lang: Source language code
            target_lang: Target language code
            identifier: Language identifier instance
            similarity_threshold: Minimum similarity for alignment
        """
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.identifier = identifier or LanguageIdentifier()
        self.similarity_threshold = similarity_threshold
        self.logger = logging.getLogger(__name__)

    def align_by_position(self,
                          source_texts: List[str],
                          target_texts: List[str]) -> List[Tuple[str, str]]:
        """
        Align by position with language verification.

        Args:
            source_texts: Source texts
            target_texts: Target texts

        Returns:
            List of aligned (source, target) pairs
        """
        aligned = []

        min_len = min(len(source_texts), len(target_texts))

        for i in range(min_len):
            src_lang, src_conf = self.identifier.identify(source_texts[i])
            tgt_lang, tgt_conf = self.identifier.identify(target_texts[i])

            # Verify languages
            if (src_lang == self.source_lang and
                tgt_lang == self.target_lang):
                aligned.append((source_texts[i], target_texts[i]))

        self.logger.info(f"Aligned {len(aligned)} pairs by position")
        return aligned

    def align_by_length(self,
                        source_texts: List[str],
                        target_texts: List[str],
                        max_ratio: float = 3.0) -> List[Tuple[str, str]]:
        """
        Align using length-based matching.

        Args:
            source_texts: Source texts
            target_texts: Target texts
            max_ratio: Maximum length ratio

        Returns:
            List of aligned pairs
        """
        # This is a simplified version
        # For production, use proper sentence alignment algorithms like Gale-Church

        aligned = []
        used_target = set()

        for src in source_texts:
            src_len = len(src.split())
            best_match = None
            best_score = float('inf')

            for j, tgt in enumerate(target_texts):
                if j in used_target:
                    continue

                tgt_len = len(tgt.split())
                ratio = max(src_len, tgt_len) / max(min(src_len, tgt_len), 1)

                if ratio <= max_ratio:
                    # Simple length difference score
                    score = abs(src_len - tgt_len)

                    if score < best_score:
                        best_score = score
                        best_match = j

            if best_match is not None:
                # Verify languages
                src_lang, _ = self.identifier.identify(src)
                tgt_lang, _ = self.identifier.identify(target_texts[best_match])

                if (src_lang == self.source_lang and
                    tgt_lang == self.target_lang):
                    aligned.append((src, target_texts[best_match]))
                    used_target.add(best_match)

        self.logger.info(f"Aligned {len(aligned)} pairs by length")
        return aligned

    def realign_corpus(self,
                       texts: List[str],
                       method: str = 'auto') -> List[Tuple[str, str]]:
        """
        Realign completely mixed corpus.

        Args:
            texts: Mixed texts
            method: Alignment method ('auto', 'position', 'length')

        Returns:
            List of aligned pairs
        """
        # First separate by language
        source_texts = []
        target_texts = []

        for text in texts:
            lang, conf = self.identifier.identify(text)

            if lang == self.source_lang:
                source_texts.append(text)
            elif lang == self.target_lang:
                target_texts.append(text)

        # Then align
        if method == 'position':
            return self.align_by_position(source_texts, target_texts)
        elif method == 'length':
            return self.align_by_length(source_texts, target_texts)
        else:  # auto
            # Try position first, fallback to length
            if abs(len(source_texts) - len(target_texts)) < len(source_texts) * 0.1:
                return self.align_by_position(source_texts, target_texts)
            else:
                return self.align_by_length(source_texts, target_texts)
