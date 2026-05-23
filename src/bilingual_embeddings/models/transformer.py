"""Transformer-based embedding implementation."""

from typing import List, Optional, Tuple, Dict, Any
import numpy as np
from bilingual_embeddings.core.base import BaseEmbedding


class TransformerEmbedding(BaseEmbedding):
    """Transformer-based embeddings using Hugging Face models."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Transformer model.

        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.model_name = config.get('embedding', {}).get('model_name', 'bert-base-multilingual-cased')
        self.pooling = config.get('embedding', {}).get('pooling', 'mean')  # mean, cls, max
        self.tokenizer = None
        self.word_embeddings = {}

    def train(self, corpus: List[List[str]]) -> None:
        """
        Extract embeddings from pretrained transformer (no training).

        Args:
            corpus: List of tokenized sentences
        """
        try:
            from transformers import AutoModel, AutoTokenizer
            import torch
        except ImportError:
            raise ImportError("Transformers and torch not installed. Install with: pip install transformers torch")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.eval()

        # Extract embeddings for unique words
        unique_words = set()
        for sentence in corpus:
            unique_words.update(sentence)

        self.vocab = unique_words

        # Compute embeddings
        with torch.no_grad():
            for word in unique_words:
                inputs = self.tokenizer(word, return_tensors='pt', padding=True)
                outputs = self.model(**inputs)

                if self.pooling == 'mean':
                    embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
                elif self.pooling == 'cls':
                    embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
                elif self.pooling == 'max':
                    embedding = outputs.last_hidden_state.max(dim=1).values.squeeze().numpy()

                self.word_embeddings[word] = embedding

        # Create vectors matrix
        self.vectors = np.array([self.word_embeddings[w] for w in sorted(unique_words)])

    def get_vector(self, word: str) -> Optional[np.ndarray]:
        """
        Get embedding vector for a word.

        Args:
            word: Word to get embedding for

        Returns:
            Embedding vector or None if word not in vocabulary
        """
        return self.word_embeddings.get(word)

    def get_similar_words(self, word: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Get most similar words using cosine similarity.

        Args:
            word: Query word
            top_k: Number of similar words to return

        Returns:
            List of (word, similarity) tuples
        """
        if word not in self.word_embeddings:
            return []

        word_vec = self.word_embeddings[word]
        similarities = []

        for other_word, other_vec in self.word_embeddings.items():
            if other_word != word:
                similarity = np.dot(word_vec, other_vec) / (
                    np.linalg.norm(word_vec) * np.linalg.norm(other_vec)
                )
                similarities.append((other_word, float(similarity)))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    def save(self, path: str) -> None:
        """
        Save embeddings to disk.

        Args:
            path: Path to save embeddings
        """
        import pickle

        data = {
            'model_name': self.model_name,
            'pooling': self.pooling,
            'word_embeddings': self.word_embeddings,
            'vocab': self.vocab
        }

        with open(path, 'wb') as f:
            pickle.dump(data, f)

    def load(self, path: str) -> None:
        """
        Load embeddings from disk.

        Args:
            path: Path to load embeddings from
        """
        import pickle

        with open(path, 'rb') as f:
            data = pickle.load(f)

        self.model_name = data['model_name']
        self.pooling = data['pooling']
        self.word_embeddings = data['word_embeddings']
        self.vocab = data['vocab']
        self.vectors = np.array([self.word_embeddings[w] for w in sorted(self.vocab)])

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
