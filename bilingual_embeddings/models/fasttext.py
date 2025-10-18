"""FastText embedding implementation."""

from typing import List, Optional, Tuple, Dict, Any
import numpy as np
from bilingual_embeddings.core.base import BaseEmbedding


class FastTextEmbedding(BaseEmbedding):
    """FastText embedding model using Gensim."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize FastText model.

        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.dimension = config.get('embedding', {}).get('dimension', 300)
        self.min_count = config.get('embedding', {}).get('min_count', 5)
        self.window = config.get('embedding', {}).get('window', 5)
        self.min_n = config.get('embedding', {}).get('min_n', 3)
        self.max_n = config.get('embedding', {}).get('max_n', 6)

    def train(self, corpus: List[List[str]]) -> None:
        """
        Train FastText model.

        Args:
            corpus: List of tokenized sentences
        """
        try:
            from gensim.models import FastText
        except ImportError:
            raise ImportError("Gensim not installed. Install with: pip install gensim")

        self.model = FastText(
            sentences=corpus,
            vector_size=self.dimension,
            window=self.window,
            min_count=self.min_count,
            min_n=self.min_n,
            max_n=self.max_n,
            workers=4,
            epochs=10
        )

        self.vocab = set(self.model.wv.index_to_key)
        self.vectors = self.model.wv.vectors

    def get_vector(self, word: str) -> Optional[np.ndarray]:
        """
        Get embedding vector for a word (handles OOV via subword information).

        Args:
            word: Word to get embedding for

        Returns:
            Embedding vector (always returns a vector, even for OOV words)
        """
        if self.model:
            return self.model.wv[word]
        return None

    def get_similar_words(self, word: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Get most similar words.

        Args:
            word: Query word
            top_k: Number of similar words to return

        Returns:
            List of (word, similarity) tuples
        """
        if self.model:
            return self.model.wv.most_similar(word, topn=top_k)
        return []

    def save(self, path: str) -> None:
        """
        Save model to disk.

        Args:
            path: Path to save model
        """
        if self.model:
            self.model.save(path)

    def load(self, path: str) -> None:
        """
        Load model from disk.

        Args:
            path: Path to load model from
        """
        try:
            from gensim.models import FastText
        except ImportError:
            raise ImportError("Gensim not installed. Install with: pip install gensim")

        self.model = FastText.load(path)
        self.vocab = set(self.model.wv.index_to_key)
        self.vectors = self.model.wv.vectors

    def get_matrix(self, words: List[str]) -> np.ndarray:
        """
        Get embedding matrix for a list of words.

        Args:
            words: List of words

        Returns:
            Matrix of embeddings (n_words x dimension)
        """
        vectors = []
        for word in words:
            vec = self.get_vector(word)
            if vec is not None:
                vectors.append(vec)

        return np.array(vectors) if vectors else np.array([])
