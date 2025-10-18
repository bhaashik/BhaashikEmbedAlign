"""Base classes for embeddings and aligners."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class BaseEmbedding(ABC):
    """Base class for embedding models."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize embedding model.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.model = None
        self.vocab = None
        self.vectors = None

    @abstractmethod
    def train(self, corpus: List[List[str]]) -> None:
        """
        Train embedding model on corpus.

        Args:
            corpus: List of tokenized sentences
        """
        pass

    @abstractmethod
    def get_vector(self, word: str) -> Optional[np.ndarray]:
        """
        Get embedding vector for a word.

        Args:
            word: Word to get embedding for

        Returns:
            Embedding vector or None if word not in vocabulary
        """
        pass

    @abstractmethod
    def get_similar_words(self, word: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Get most similar words.

        Args:
            word: Query word
            top_k: Number of similar words to return

        Returns:
            List of (word, similarity) tuples
        """
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """
        Save model to disk.

        Args:
            path: Path to save model
        """
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """
        Load model from disk.

        Args:
            path: Path to load model from
        """
        pass

    def get_vocabulary(self) -> List[str]:
        """
        Get vocabulary.

        Returns:
            List of words in vocabulary
        """
        return list(self.vocab) if self.vocab else []

    def get_dimension(self) -> int:
        """
        Get embedding dimension.

        Returns:
            Embedding dimension
        """
        if self.vectors is not None:
            return self.vectors.shape[1]
        return self.config.get('dimension', 300)


class BaseAligner(ABC):
    """Base class for word alignment models."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize aligner.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.model = None

    @abstractmethod
    def train(self,
              source_sentences: List[List[str]],
              target_sentences: List[List[str]]) -> None:
        """
        Train alignment model on parallel corpus.

        Args:
            source_sentences: List of tokenized source sentences
            target_sentences: List of tokenized target sentences
        """
        pass

    @abstractmethod
    def align(self,
              source_sentence: List[str],
              target_sentence: List[str]) -> List[Tuple[int, int]]:
        """
        Align a sentence pair.

        Args:
            source_sentence: Tokenized source sentence
            target_sentence: Tokenized target sentence

        Returns:
            List of (source_idx, target_idx) alignment pairs
        """
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """
        Save alignment model.

        Args:
            path: Path to save model
        """
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """
        Load alignment model.

        Args:
            path: Path to load model from
        """
        pass


class BaseMapper(ABC):
    """Base class for cross-lingual mapping."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize mapper.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.mapping_matrix = None

    @abstractmethod
    def learn_mapping(self,
                      source_embeddings: np.ndarray,
                      target_embeddings: np.ndarray,
                      seed_dict: Optional[Dict[str, str]] = None) -> None:
        """
        Learn mapping from source to target space.

        Args:
            source_embeddings: Source language embeddings
            target_embeddings: Target language embeddings
            seed_dict: Optional seed dictionary for supervised mapping
        """
        pass

    @abstractmethod
    def map(self, source_embedding: np.ndarray) -> np.ndarray:
        """
        Map source embedding to target space.

        Args:
            source_embedding: Source embedding vector

        Returns:
            Mapped embedding in target space
        """
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """
        Save mapping.

        Args:
            path: Path to save mapping
        """
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """
        Load mapping.

        Args:
            path: Path to load mapping from
        """
        pass
