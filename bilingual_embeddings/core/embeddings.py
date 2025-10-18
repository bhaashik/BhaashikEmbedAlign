"""
BilingualEmbedding class for managing bilingual word embeddings.

This module provides the main class for creating, loading, and managing
bilingual embeddings between two languages.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class BilingualEmbedding:
    """
    A class to represent and manage bilingual embeddings.
    
    This class provides methods to create, load, save, and query bilingual
    embeddings between a source and target language.
    
    Attributes:
        source_lang (str): Source language code (e.g., 'en', 'hi')
        target_lang (str): Target language code (e.g., 'fr', 'de')
        embedding_dim (int): Dimensionality of the embedding vectors
        source_embeddings (np.ndarray): Embedding matrix for source language
        target_embeddings (np.ndarray): Embedding matrix for target language
    """
    
    def __init__(
        self,
        source_lang: str,
        target_lang: str,
        embedding_dim: int = 300
    ):
        """
        Initialize a BilingualEmbedding instance.
        
        Args:
            source_lang: Code for the source language
            target_lang: Code for the target language
            embedding_dim: Dimensionality of embedding vectors (default: 300)
        """
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.embedding_dim = embedding_dim
        self.source_embeddings: Optional[np.ndarray] = None
        self.target_embeddings: Optional[np.ndarray] = None
        self.source_vocab: Optional[Dict[str, int]] = None
        self.target_vocab: Optional[Dict[str, int]] = None
        
        logger.info(
            f"Initialized BilingualEmbedding for {source_lang}-{target_lang} "
            f"with dimension {embedding_dim}"
        )
    
    def load_embeddings(
        self,
        source_embeddings: np.ndarray,
        target_embeddings: np.ndarray,
        source_vocab: Dict[str, int],
        target_vocab: Dict[str, int]
    ) -> None:
        """
        Load pre-trained embeddings for both languages.
        
        Args:
            source_embeddings: Embedding matrix for source language
            target_embeddings: Embedding matrix for target language
            source_vocab: Vocabulary dictionary for source language
            target_vocab: Vocabulary dictionary for target language
        
        Raises:
            ValueError: If embedding dimensions don't match
        """
        if source_embeddings.shape[1] != target_embeddings.shape[1]:
            raise ValueError(
                f"Embedding dimensions must match: "
                f"{source_embeddings.shape[1]} != {target_embeddings.shape[1]}"
            )
        
        self.source_embeddings = source_embeddings
        self.target_embeddings = target_embeddings
        self.source_vocab = source_vocab
        self.target_vocab = target_vocab
        self.embedding_dim = source_embeddings.shape[1]
        
        logger.info(
            f"Loaded embeddings: {len(source_vocab)} source words, "
            f"{len(target_vocab)} target words"
        )
    
    def get_source_vector(self, word: str) -> Optional[np.ndarray]:
        """
        Get the embedding vector for a source language word.
        
        Args:
            word: The word to look up
        
        Returns:
            The embedding vector or None if word not found
        """
        if self.source_vocab is None or self.source_embeddings is None:
            logger.warning("Source embeddings not loaded")
            return None
        
        idx = self.source_vocab.get(word)
        if idx is None:
            logger.debug(f"Word '{word}' not found in source vocabulary")
            return None
        
        return self.source_embeddings[idx]
    
    def get_target_vector(self, word: str) -> Optional[np.ndarray]:
        """
        Get the embedding vector for a target language word.
        
        Args:
            word: The word to look up
        
        Returns:
            The embedding vector or None if word not found
        """
        if self.target_vocab is None or self.target_embeddings is None:
            logger.warning("Target embeddings not loaded")
            return None
        
        idx = self.target_vocab.get(word)
        if idx is None:
            logger.debug(f"Word '{word}' not found in target vocabulary")
            return None
        
        return self.target_embeddings[idx]
    
    def compute_similarity(
        self,
        source_word: str,
        target_word: str
    ) -> Optional[float]:
        """
        Compute cosine similarity between source and target word embeddings.
        
        Args:
            source_word: Word in source language
            target_word: Word in target language
        
        Returns:
            Cosine similarity score or None if words not found
        """
        source_vec = self.get_source_vector(source_word)
        target_vec = self.get_target_vector(target_word)
        
        if source_vec is None or target_vec is None:
            return None
        
        # Compute cosine similarity
        dot_product = np.dot(source_vec, target_vec)
        norm_product = np.linalg.norm(source_vec) * np.linalg.norm(target_vec)
        
        if norm_product == 0:
            return 0.0
        
        return float(dot_product / norm_product)
    
    def find_nearest_neighbors(
        self,
        word: str,
        k: int = 10,
        source_to_target: bool = True
    ) -> List[Tuple[str, float]]:
        """
        Find k nearest neighbors for a word in the other language.
        
        Args:
            word: The query word
            k: Number of neighbors to return
            source_to_target: If True, search target lang for source word;
                            if False, search source lang for target word
        
        Returns:
            List of (word, similarity) tuples
        """
        if source_to_target:
            query_vec = self.get_source_vector(word)
            search_embeddings = self.target_embeddings
            search_vocab = self.target_vocab
        else:
            query_vec = self.get_target_vector(word)
            search_embeddings = self.source_embeddings
            search_vocab = self.source_vocab
        
        if query_vec is None or search_embeddings is None or search_vocab is None:
            logger.warning("Required embeddings not loaded")
            return []
        
        # Compute similarities with all words
        similarities = np.dot(search_embeddings, query_vec)
        norms = np.linalg.norm(search_embeddings, axis=1) * np.linalg.norm(query_vec)
        
        # Avoid division by zero
        valid_indices = norms > 0
        similarities[valid_indices] /= norms[valid_indices]
        
        # Get top k indices
        top_k_indices = np.argsort(similarities)[-k:][::-1]
        
        # Convert to word-similarity pairs
        reverse_vocab = {idx: word for word, idx in search_vocab.items()}
        results = [
            (reverse_vocab[idx], float(similarities[idx]))
            for idx in top_k_indices
            if idx in reverse_vocab
        ]
        
        return results
    
    def save(self, filepath: str) -> None:
        """
        Save the bilingual embeddings to disk.
        
        Args:
            filepath: Path to save the embeddings
        """
        data = {
            'source_lang': self.source_lang,
            'target_lang': self.target_lang,
            'embedding_dim': self.embedding_dim,
            'source_embeddings': self.source_embeddings,
            'target_embeddings': self.target_embeddings,
            'source_vocab': self.source_vocab,
            'target_vocab': self.target_vocab
        }
        np.savez(filepath, **data)
        logger.info(f"Saved embeddings to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'BilingualEmbedding':
        """
        Load bilingual embeddings from disk.
        
        Args:
            filepath: Path to the saved embeddings
        
        Returns:
            BilingualEmbedding instance with loaded data
        """
        data = np.load(filepath, allow_pickle=True)
        
        instance = cls(
            source_lang=str(data['source_lang']),
            target_lang=str(data['target_lang']),
            embedding_dim=int(data['embedding_dim'])
        )
        
        instance.load_embeddings(
            source_embeddings=data['source_embeddings'],
            target_embeddings=data['target_embeddings'],
            source_vocab=data['source_vocab'].item(),
            target_vocab=data['target_vocab'].item()
        )
        
        logger.info(f"Loaded embeddings from {filepath}")
        return instance
