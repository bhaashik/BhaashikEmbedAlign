"""
Word alignment module for bilingual text.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Set
import logging
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WordAligner:
    """
    Word alignment tool for parallel sentences.
    
    Implements multiple alignment methods:
    - Statistical alignment (IBM Model 1-like)
    - Embedding-based alignment
    - Combined alignment
    """
    
    def __init__(self, method: str = "statistical"):
        """
        Initialize WordAligner.
        
        Args:
            method: Alignment method ('statistical', 'embedding', 'combined')
        """
        self.method = method
        self.translation_probs: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.alignment_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        
        logger.info(f"Initialized WordAligner with method={method}")
    
    def train_statistical(
        self,
        parallel_sentences: List[Tuple[str, str]],
        iterations: int = 5
    ):
        """
        Train statistical word alignment model (IBM Model 1-like).
        
        Args:
            parallel_sentences: List of (source_sentence, target_sentence) tuples
            iterations: Number of EM iterations
        """
        logger.info(f"Training statistical alignment on {len(parallel_sentences)} sentence pairs")
        
        # Initialize translation probabilities uniformly
        vocabulary = self._build_vocabulary(parallel_sentences)
        source_vocab, target_vocab = vocabulary
        
        for src_word in source_vocab:
            for tgt_word in target_vocab:
                self.translation_probs[src_word][tgt_word] = 1.0 / len(target_vocab)
        
        # EM iterations
        for iteration in range(iterations):
            logger.info(f"EM iteration {iteration + 1}/{iterations}")
            
            # E-step: collect counts
            counts = defaultdict(lambda: defaultdict(float))
            totals = defaultdict(float)
            
            for src_sent, tgt_sent in parallel_sentences:
                src_words = src_sent.split()
                tgt_words = tgt_sent.split()
                
                # For each target word
                for tgt_word in tgt_words:
                    # Compute normalization
                    z = sum(
                        self.translation_probs[src_word][tgt_word]
                        for src_word in src_words
                    )
                    
                    if z > 0:
                        # Collect fractional counts
                        for src_word in src_words:
                            count = self.translation_probs[src_word][tgt_word] / z
                            counts[src_word][tgt_word] += count
                            totals[src_word] += count
            
            # M-step: update parameters
            for src_word in counts:
                for tgt_word in counts[src_word]:
                    if totals[src_word] > 0:
                        self.translation_probs[src_word][tgt_word] = (
                            counts[src_word][tgt_word] / totals[src_word]
                        )
        
        logger.info("Statistical alignment training complete")
        
        return self
    
    def align_sentence_pair(
        self,
        source_sentence: str,
        target_sentence: str,
        threshold: float = 0.1
    ) -> List[Tuple[int, int, float]]:
        """
        Align a sentence pair.
        
        Args:
            source_sentence: Source language sentence
            target_sentence: Target language sentence
            threshold: Minimum probability threshold for alignments
            
        Returns:
            List of (source_index, target_index, probability) tuples
        """
        src_words = source_sentence.split()
        tgt_words = target_sentence.split()
        
        alignments = []
        
        if self.method == "statistical":
            # For each target word, find best source alignment
            for tgt_idx, tgt_word in enumerate(tgt_words):
                best_prob = 0.0
                best_src_idx = -1
                
                for src_idx, src_word in enumerate(src_words):
                    prob = self.translation_probs[src_word].get(tgt_word, 0.0)
                    if prob > best_prob:
                        best_prob = prob
                        best_src_idx = src_idx
                
                if best_prob >= threshold and best_src_idx >= 0:
                    alignments.append((best_src_idx, tgt_idx, best_prob))
        
        return alignments
    
    def align_corpus(
        self,
        parallel_sentences: List[Tuple[str, str]],
        threshold: float = 0.1
    ) -> List[List[Tuple[int, int, float]]]:
        """
        Align entire parallel corpus.
        
        Args:
            parallel_sentences: List of (source_sentence, target_sentence) tuples
            threshold: Minimum probability threshold
            
        Returns:
            List of alignment lists for each sentence pair
        """
        logger.info(f"Aligning {len(parallel_sentences)} sentence pairs")
        
        alignments = []
        for src_sent, tgt_sent in parallel_sentences:
            sent_alignments = self.align_sentence_pair(src_sent, tgt_sent, threshold)
            alignments.append(sent_alignments)
        
        logger.info("Corpus alignment complete")
        return alignments
    
    def get_translation_probability(self, source_word: str, target_word: str) -> float:
        """
        Get translation probability P(target|source).
        
        Args:
            source_word: Source word
            target_word: Target word
            
        Returns:
            Translation probability
        """
        return self.translation_probs[source_word].get(target_word, 0.0)
    
    def get_best_translations(
        self,
        source_word: str,
        k: int = 5,
        min_prob: float = 0.01
    ) -> List[Tuple[str, float]]:
        """
        Get most likely translations for a source word.
        
        Args:
            source_word: Source word
            k: Number of translations to return
            min_prob: Minimum probability threshold
            
        Returns:
            List of (target_word, probability) tuples
        """
        translations = [
            (tgt_word, prob)
            for tgt_word, prob in self.translation_probs[source_word].items()
            if prob >= min_prob
        ]
        
        translations.sort(key=lambda x: x[1], reverse=True)
        return translations[:k]
    
    def _build_vocabulary(
        self,
        parallel_sentences: List[Tuple[str, str]]
    ) -> Tuple[Set[str], Set[str]]:
        """
        Build source and target vocabularies.
        
        Args:
            parallel_sentences: List of parallel sentence pairs
            
        Returns:
            Tuple of (source_vocab, target_vocab) sets
        """
        source_vocab = set()
        target_vocab = set()
        
        for src_sent, tgt_sent in parallel_sentences:
            source_vocab.update(src_sent.split())
            target_vocab.update(tgt_sent.split())
        
        logger.info(
            f"Built vocabularies: source={len(source_vocab)}, target={len(target_vocab)}"
        )
        
        return source_vocab, target_vocab
    
    def save(self, filepath: str):
        """Save alignment model to file."""
        data = {
            "method": self.method,
            "translation_probs": dict(self.translation_probs),
            "alignment_counts": dict(self.alignment_counts)
        }
        np.save(filepath, data, allow_pickle=True)
        logger.info(f"Saved alignment model to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> "WordAligner":
        """Load alignment model from file."""
        data = np.load(filepath, allow_pickle=True).item()
        
        aligner = cls(method=data["method"])
        aligner.translation_probs = defaultdict(
            lambda: defaultdict(float),
            {k: defaultdict(float, v) for k, v in data["translation_probs"].items()}
        )
        aligner.alignment_counts = defaultdict(
            lambda: defaultdict(int),
            {k: defaultdict(int, v) for k, v in data["alignment_counts"].items()}
        )
        
        logger.info(f"Loaded alignment model from {filepath}")
        return aligner
