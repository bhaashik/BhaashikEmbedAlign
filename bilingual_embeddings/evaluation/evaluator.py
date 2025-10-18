"""
EmbeddingEvaluator class for evaluating bilingual embeddings.

This module provides functionality for evaluating embedding quality
using various metrics and tasks.
"""

from typing import Dict, List, Tuple, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)


class EmbeddingEvaluator:
    """
    A class for evaluating bilingual embedding quality.
    
    This class implements various evaluation metrics including
    dictionary induction, word similarity, and translation accuracy.
    
    Attributes:
        metrics (Dict): Stores computed evaluation metrics
    """
    
    def __init__(self):
        """Initialize an EmbeddingEvaluator instance."""
        self.metrics: Dict[str, float] = {}
        logger.info("Initialized EmbeddingEvaluator")
    
    def evaluate_dictionary_induction(
        self,
        source_embeddings: np.ndarray,
        target_embeddings: np.ndarray,
        test_dict: Dict[int, int],
        k: int = 1
    ) -> float:
        """
        Evaluate using dictionary induction task.
        
        Args:
            source_embeddings: Source language embeddings
            target_embeddings: Target language embeddings
            test_dict: Test dictionary (source_idx -> target_idx)
            k: Number of nearest neighbors to consider (P@k)
        
        Returns:
            Precision at k score
        """
        logger.info(
            f"Evaluating dictionary induction with {len(test_dict)} word pairs"
        )
        
        correct = 0
        total = len(test_dict)
        
        for src_idx, tgt_idx in test_dict.items():
            # Get source embedding
            src_vec = source_embeddings[src_idx]
            
            # Compute similarities with all target embeddings
            similarities = np.dot(target_embeddings, src_vec)
            
            # Get top k target indices
            top_k_indices = np.argsort(similarities)[-k:][::-1]
            
            # Check if correct target is in top k
            if tgt_idx in top_k_indices:
                correct += 1
        
        precision_at_k = correct / max(total, 1)
        self.metrics[f'P@{k}'] = precision_at_k
        
        logger.info(f"Dictionary induction P@{k}: {precision_at_k:.4f}")
        
        return precision_at_k
    
    def evaluate_word_similarity(
        self,
        embeddings: np.ndarray,
        vocab: Dict[str, int],
        similarity_dataset: List[Tuple[str, str, float]]
    ) -> float:
        """
        Evaluate using word similarity task.
        
        Args:
            embeddings: Word embeddings
            vocab: Vocabulary dictionary
            similarity_dataset: List of (word1, word2, human_score) tuples
        
        Returns:
            Spearman correlation coefficient
        """
        from scipy.stats import spearmanr
        
        logger.info(
            f"Evaluating word similarity on {len(similarity_dataset)} word pairs"
        )
        
        model_scores = []
        human_scores = []
        
        for word1, word2, human_score in similarity_dataset:
            # Get word indices
            idx1 = vocab.get(word1)
            idx2 = vocab.get(word2)
            
            if idx1 is None or idx2 is None:
                continue
            
            # Compute cosine similarity
            vec1 = embeddings[idx1]
            vec2 = embeddings[idx2]
            
            similarity = np.dot(vec1, vec2) / (
                np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-10
            )
            
            model_scores.append(similarity)
            human_scores.append(human_score)
        
        if len(model_scores) < 2:
            logger.warning("Not enough valid word pairs for correlation")
            return 0.0
        
        correlation, _ = spearmanr(model_scores, human_scores)
        self.metrics['word_similarity'] = correlation
        
        logger.info(f"Word similarity correlation: {correlation:.4f}")
        
        return correlation
    
    def evaluate_nearest_neighbors(
        self,
        source_embeddings: np.ndarray,
        target_embeddings: np.ndarray,
        source_vocab: Dict[str, int],
        target_vocab: Dict[str, int],
        gold_translations: Dict[str, str],
        k: int = 5
    ) -> Dict[str, float]:
        """
        Evaluate translation quality using nearest neighbors.
        
        Args:
            source_embeddings: Source language embeddings
            target_embeddings: Target language embeddings
            source_vocab: Source vocabulary
            target_vocab: Target vocabulary
            gold_translations: Gold standard translations
            k: Number of nearest neighbors to retrieve
        
        Returns:
            Dictionary with precision, recall, and F1 scores
        """
        logger.info(
            f"Evaluating nearest neighbors with k={k} on "
            f"{len(gold_translations)} word pairs"
        )
        
        reverse_target_vocab = {idx: word for word, idx in target_vocab.items()}
        
        precision_sum = 0.0
        recall_sum = 0.0
        valid_pairs = 0
        
        for source_word, target_word in gold_translations.items():
            # Get source word index
            src_idx = source_vocab.get(source_word)
            if src_idx is None:
                continue
            
            # Get source embedding
            src_vec = source_embeddings[src_idx]
            
            # Compute similarities with all target embeddings
            similarities = np.dot(target_embeddings, src_vec)
            
            # Get top k target indices
            top_k_indices = np.argsort(similarities)[-k:][::-1]
            retrieved_words = [
                reverse_target_vocab.get(idx, '')
                for idx in top_k_indices
            ]
            
            # Check if gold translation is in retrieved words
            if target_word in retrieved_words:
                precision_sum += 1.0 / k  # Simplified precision
                recall_sum += 1.0
            
            valid_pairs += 1
        
        if valid_pairs == 0:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
        
        precision = precision_sum / valid_pairs
        recall = recall_sum / valid_pairs
        f1 = 2 * precision * recall / (precision + recall + 1e-10)
        
        results = {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
        self.metrics.update(results)
        
        logger.info(
            f"Nearest neighbor evaluation - "
            f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}"
        )
        
        return results
    
    def evaluate_cross_lingual_similarity(
        self,
        source_embeddings: np.ndarray,
        target_embeddings: np.ndarray,
        word_pairs: List[Tuple[int, int]]
    ) -> float:
        """
        Evaluate cross-lingual similarity for word pairs.
        
        Args:
            source_embeddings: Source language embeddings
            target_embeddings: Target language embeddings
            word_pairs: List of (source_idx, target_idx) pairs
        
        Returns:
            Average cosine similarity
        """
        logger.info(
            f"Evaluating cross-lingual similarity on {len(word_pairs)} word pairs"
        )
        
        similarities = []
        
        for src_idx, tgt_idx in word_pairs:
            src_vec = source_embeddings[src_idx]
            tgt_vec = target_embeddings[tgt_idx]
            
            similarity = np.dot(src_vec, tgt_vec) / (
                np.linalg.norm(src_vec) * np.linalg.norm(tgt_vec) + 1e-10
            )
            
            similarities.append(similarity)
        
        avg_similarity = np.mean(similarities)
        self.metrics['cross_lingual_similarity'] = avg_similarity
        
        logger.info(f"Average cross-lingual similarity: {avg_similarity:.4f}")
        
        return avg_similarity
    
    def get_metrics(self) -> Dict[str, float]:
        """
        Get all computed metrics.
        
        Returns:
            Dictionary of metric names and values
        """
        return self.metrics.copy()
    
    def print_metrics(self) -> None:
        """Print all computed metrics."""
        print("\nEvaluation Metrics:")
        print("-" * 40)
        for metric_name, value in self.metrics.items():
            print(f"{metric_name:30s}: {value:.4f}")
        print("-" * 40)
