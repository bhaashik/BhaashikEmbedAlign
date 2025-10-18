"""
WordAligner class for word alignment in parallel corpora.

This module provides functionality for aligning words between parallel
sentences in source and target languages.
"""

from typing import List, Tuple, Dict, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)


class WordAligner:
    """
    A class for performing word alignment between parallel sentences.
    
    This class implements various word alignment algorithms including
    statistical methods and embedding-based methods.
    
    Attributes:
        alignment_method (str): The alignment method to use
        alignment_scores (Dict): Stores alignment probabilities/scores
    """
    
    def __init__(self, alignment_method: str = "statistical"):
        """
        Initialize a WordAligner instance.
        
        Args:
            alignment_method: Method for alignment ('statistical', 'embedding', 'hybrid')
        """
        self.alignment_method = alignment_method
        self.alignment_scores: Dict[Tuple[str, str], float] = {}
        
        logger.info(f"Initialized WordAligner with method: {alignment_method}")
    
    def align_sentence_pair(
        self,
        source_sentence: List[str],
        target_sentence: List[str]
    ) -> List[Tuple[int, int]]:
        """
        Align words in a sentence pair.
        
        Args:
            source_sentence: Tokenized source sentence
            target_sentence: Tokenized target sentence
        
        Returns:
            List of (source_idx, target_idx) alignment pairs
        """
        alignments = []
        
        if self.alignment_method == "statistical":
            alignments = self._statistical_alignment(source_sentence, target_sentence)
        elif self.alignment_method == "embedding":
            alignments = self._embedding_alignment(source_sentence, target_sentence)
        else:
            logger.warning(f"Unknown alignment method: {self.alignment_method}")
        
        return alignments
    
    def _statistical_alignment(
        self,
        source_sentence: List[str],
        target_sentence: List[str]
    ) -> List[Tuple[int, int]]:
        """
        Perform statistical word alignment (e.g., IBM Model-like).
        
        Args:
            source_sentence: Tokenized source sentence
            target_sentence: Tokenized target sentence
        
        Returns:
            List of (source_idx, target_idx) alignment pairs
        """
        alignments = []
        
        # Simple alignment based on stored scores
        for src_idx, src_word in enumerate(source_sentence):
            best_score = 0.0
            best_tgt_idx = -1
            
            for tgt_idx, tgt_word in enumerate(target_sentence):
                score = self.alignment_scores.get((src_word, tgt_word), 0.0)
                
                if score > best_score:
                    best_score = score
                    best_tgt_idx = tgt_idx
            
            if best_tgt_idx >= 0 and best_score > 0.1:  # Threshold
                alignments.append((src_idx, best_tgt_idx))
        
        return alignments
    
    def _embedding_alignment(
        self,
        source_sentence: List[str],
        target_sentence: List[str]
    ) -> List[Tuple[int, int]]:
        """
        Perform embedding-based word alignment.
        
        Args:
            source_sentence: Tokenized source sentence
            target_sentence: Tokenized target sentence
        
        Returns:
            List of (source_idx, target_idx) alignment pairs
        """
        # Placeholder for embedding-based alignment
        logger.info("Embedding-based alignment not yet implemented")
        return []
    
    def train_from_parallel_corpus(
        self,
        source_corpus: List[List[str]],
        target_corpus: List[List[str]],
        num_iterations: int = 5
    ) -> None:
        """
        Train alignment model from parallel corpus.
        
        Args:
            source_corpus: List of tokenized source sentences
            target_corpus: List of tokenized target sentences
            num_iterations: Number of training iterations
        
        Raises:
            ValueError: If corpus sizes don't match
        """
        if len(source_corpus) != len(target_corpus):
            raise ValueError(
                f"Corpus sizes must match: {len(source_corpus)} != {len(target_corpus)}"
            )
        
        logger.info(
            f"Training alignment model on {len(source_corpus)} sentence pairs "
            f"for {num_iterations} iterations"
        )
        
        # Initialize uniform alignment probabilities
        word_pairs = set()
        for src_sent, tgt_sent in zip(source_corpus, target_corpus):
            for src_word in src_sent:
                for tgt_word in tgt_sent:
                    word_pairs.add((src_word, tgt_word))
        
        # Initialize scores
        for pair in word_pairs:
            self.alignment_scores[pair] = 1.0 / len(word_pairs)
        
        # Simple EM-like training
        for iteration in range(num_iterations):
            counts = {}
            totals = {}
            
            # E-step: collect alignment counts
            for src_sent, tgt_sent in zip(source_corpus, target_corpus):
                for src_word in src_sent:
                    # Normalize over target words
                    total = sum(
                        self.alignment_scores.get((src_word, tgt_word), 0.0)
                        for tgt_word in tgt_sent
                    )
                    
                    if total > 0:
                        for tgt_word in tgt_sent:
                            score = self.alignment_scores.get((src_word, tgt_word), 0.0)
                            count = score / total
                            
                            counts[(src_word, tgt_word)] = counts.get(
                                (src_word, tgt_word), 0.0
                            ) + count
                            totals[src_word] = totals.get(src_word, 0.0) + count
            
            # M-step: update alignment scores
            for (src_word, tgt_word), count in counts.items():
                if totals.get(src_word, 0) > 0:
                    self.alignment_scores[(src_word, tgt_word)] = (
                        count / totals[src_word]
                    )
            
            logger.debug(f"Completed iteration {iteration + 1}/{num_iterations}")
        
        logger.info("Alignment training completed")
    
    def get_alignment_score(
        self,
        source_word: str,
        target_word: str
    ) -> float:
        """
        Get alignment score for a word pair.
        
        Args:
            source_word: Source language word
            target_word: Target language word
        
        Returns:
            Alignment score (0 to 1)
        """
        return self.alignment_scores.get((source_word, target_word), 0.0)
    
    def save(self, filepath: str) -> None:
        """
        Save alignment model to file.
        
        Args:
            filepath: Path to save the model
        """
        import json
        
        data = {
            'alignment_method': self.alignment_method,
            'alignment_scores': {
                f"{src}|||{tgt}": score
                for (src, tgt), score in self.alignment_scores.items()
            }
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved alignment model to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'WordAligner':
        """
        Load alignment model from file.
        
        Args:
            filepath: Path to the saved model
        
        Returns:
            WordAligner instance with loaded data
        """
        import json
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        aligner = cls(alignment_method=data['alignment_method'])
        
        # Parse alignment scores
        aligner.alignment_scores = {
            tuple(key.split('|||')): score
            for key, score in data['alignment_scores'].items()
        }
        
        logger.info(f"Loaded alignment model from {filepath}")
        return aligner
