"""Word2Vec embedding implementation."""

from typing import List, Optional, Tuple, Dict, Any
import numpy as np
from bilingual_embeddings.core.base import BaseEmbedding


class Word2VecEmbedding(BaseEmbedding):
    """Word2Vec embedding model using Gensim."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Word2Vec model.

        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.dimension = config.get('embedding', {}).get('dimension', 300)
        self.min_count = config.get('embedding', {}).get('min_count', 5)
        self.window = config.get('embedding', {}).get('window', 5)
        self.algorithm = config.get('embedding', {}).get('algorithm', 'skipgram')

    def train(self, corpus: List[List[str]]) -> None:
        """
        Train Word2Vec model.

        Args:
            corpus: List of tokenized sentences
        """
        try:
            from gensim.models import Word2Vec
        except ImportError:
            raise ImportError("Gensim not installed. Install with: pip install gensim")

        # Convert algorithm name
        sg = 1 if self.algorithm == 'skipgram' else 0

        self.model = Word2Vec(
            sentences=corpus,
            vector_size=self.dimension,
            window=self.window,
            min_count=self.min_count,
            sg=sg,
            workers=4,
            epochs=10
        )

        self.vocab = set(self.model.wv.index_to_key)
        self.vectors = self.model.wv.vectors

    def get_vector(self, word: str) -> Optional[np.ndarray]:
        """
        Get embedding vector for a word.

        Args:
            word: Word to get embedding for

        Returns:
            Embedding vector or None if word not in vocabulary
        """
        if self.model and word in self.model.wv:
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
        if self.model and word in self.model.wv:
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
            from gensim.models import Word2Vec
        except ImportError:
            raise ImportError("Gensim not installed. Install with: pip install gensim")

        self.model = Word2Vec.load(path)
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
