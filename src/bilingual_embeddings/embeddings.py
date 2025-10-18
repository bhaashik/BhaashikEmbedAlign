"""
Core module for creating bilingual embeddings using various resources.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from gensim.models import Word2Vec, FastText
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BilingualEmbedding:
    """
    Main class for creating and managing bilingual embeddings.
    
    Supports multiple methods:
    - Parallel corpus-based embeddings
    - Monolingual embeddings with alignment
    - Comparable corpus-based embeddings
    """
    
    def __init__(
        self,
        source_lang: str,
        target_lang: str,
        embedding_dim: int = 300,
        method: str = "parallel"
    ):
        """
        Initialize BilingualEmbedding.
        
        Args:
            source_lang: Source language code (e.g., 'en', 'hi')
            target_lang: Target language code
            embedding_dim: Dimension of embeddings
            method: Method to use ('parallel', 'comparable', 'monolingual')
        """
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.embedding_dim = embedding_dim
        self.method = method
        
        self.source_embeddings: Optional[Dict[str, np.ndarray]] = None
        self.target_embeddings: Optional[Dict[str, np.ndarray]] = None
        self.transformation_matrix: Optional[np.ndarray] = None
        
        logger.info(
            f"Initialized BilingualEmbedding for {source_lang}-{target_lang} "
            f"with method={method}, dim={embedding_dim}"
        )
    
    def train_from_parallel_corpus(
        self,
        parallel_sentences: List[Tuple[str, str]],
        window: int = 5,
        min_count: int = 5,
        epochs: int = 10
    ):
        """
        Train bilingual embeddings from parallel corpus.
        
        Args:
            parallel_sentences: List of (source_sentence, target_sentence) tuples
            window: Context window size
            min_count: Minimum word frequency
            epochs: Number of training epochs
        """
        logger.info(f"Training from {len(parallel_sentences)} parallel sentences")
        
        # Prepare sentences
        source_sentences = [sent.split() for sent, _ in parallel_sentences]
        target_sentences = [sent.split() for _, sent in parallel_sentences]
        
        # Train source language embeddings
        logger.info(f"Training {self.source_lang} embeddings...")
        source_model = Word2Vec(
            sentences=source_sentences,
            vector_size=self.embedding_dim,
            window=window,
            min_count=min_count,
            epochs=epochs,
            workers=4
        )
        
        # Train target language embeddings
        logger.info(f"Training {self.target_lang} embeddings...")
        target_model = Word2Vec(
            sentences=target_sentences,
            vector_size=self.embedding_dim,
            window=window,
            min_count=min_count,
            epochs=epochs,
            workers=4
        )
        
        # Store embeddings
        self.source_embeddings = {
            word: source_model.wv[word] for word in source_model.wv.index_to_key
        }
        self.target_embeddings = {
            word: target_model.wv[word] for word in target_model.wv.index_to_key
        }
        
        logger.info(
            f"Training complete. Source vocab: {len(self.source_embeddings)}, "
            f"Target vocab: {len(self.target_embeddings)}"
        )
        
        return self
    
    def train_from_monolingual(
        self,
        source_sentences: List[str],
        target_sentences: List[str],
        seed_dictionary: Dict[str, str],
        window: int = 5,
        min_count: int = 5,
        epochs: int = 10
    ):
        """
        Train bilingual embeddings from monolingual corpora with seed dictionary.
        
        Args:
            source_sentences: List of source language sentences
            target_sentences: List of target language sentences
            seed_dictionary: Dictionary mapping source words to target words
            window: Context window size
            min_count: Minimum word frequency
            epochs: Number of training epochs
        """
        logger.info(
            f"Training from monolingual corpora with {len(seed_dictionary)} seed pairs"
        )
        
        # Prepare sentences
        source_sents = [sent.split() for sent in source_sentences]
        target_sents = [sent.split() for sent in target_sentences]
        
        # Train separate embeddings
        source_model = Word2Vec(
            sentences=source_sents,
            vector_size=self.embedding_dim,
            window=window,
            min_count=min_count,
            epochs=epochs,
            workers=4
        )
        
        target_model = Word2Vec(
            sentences=target_sents,
            vector_size=self.embedding_dim,
            window=window,
            min_count=min_count,
            epochs=epochs,
            workers=4
        )
        
        # Store embeddings
        self.source_embeddings = {
            word: source_model.wv[word] for word in source_model.wv.index_to_key
        }
        self.target_embeddings = {
            word: target_model.wv[word] for word in target_model.wv.index_to_key
        }
        
        # Learn transformation using seed dictionary
        self._learn_transformation(seed_dictionary)
        
        logger.info("Monolingual training complete with transformation learned")
        
        return self
    
    def _learn_transformation(self, seed_dictionary: Dict[str, str]):
        """
        Learn linear transformation between embedding spaces using seed dictionary.
        
        Args:
            seed_dictionary: Dictionary mapping source words to target words
        """
        # Collect word pairs that exist in both embeddings
        source_vecs = []
        target_vecs = []
        
        for src_word, tgt_word in seed_dictionary.items():
            if src_word in self.source_embeddings and tgt_word in self.target_embeddings:
                source_vecs.append(self.source_embeddings[src_word])
                target_vecs.append(self.target_embeddings[tgt_word])
        
        if len(source_vecs) < 10:
            logger.warning(
                f"Only {len(source_vecs)} word pairs found in embeddings. "
                "Transformation may be unreliable."
            )
            return
        
        # Learn orthogonal transformation (Procrustes analysis)
        X = np.array(source_vecs)
        Y = np.array(target_vecs)
        
        # Compute SVD
        U, _, Vt = np.linalg.svd(Y.T @ X)
        
        # Compute transformation matrix
        self.transformation_matrix = U @ Vt
        
        logger.info(
            f"Learned transformation from {len(source_vecs)} word pairs"
        )
    
    def get_source_vector(self, word: str) -> Optional[np.ndarray]:
        """Get embedding vector for source language word."""
        if self.source_embeddings and word in self.source_embeddings:
            return self.source_embeddings[word]
        return None
    
    def get_target_vector(self, word: str) -> Optional[np.ndarray]:
        """Get embedding vector for target language word."""
        if self.target_embeddings and word in self.target_embeddings:
            return self.target_embeddings[word]
        return None
    
    def get_nearest_neighbors(
        self,
        word: str,
        language: str = "source",
        k: int = 10,
        cross_lingual: bool = False
    ) -> List[Tuple[str, float]]:
        """
        Get k nearest neighbors for a word.
        
        Args:
            word: Word to find neighbors for
            language: 'source' or 'target'
            k: Number of neighbors
            cross_lingual: If True, find neighbors in the other language
            
        Returns:
            List of (word, similarity) tuples
        """
        if language == "source":
            if not self.source_embeddings or word not in self.source_embeddings:
                return []
            
            word_vec = self.source_embeddings[word]
            
            if cross_lingual:
                if self.transformation_matrix is None:
                    logger.warning("No transformation matrix available")
                    return []
                
                # Transform to target space
                word_vec = word_vec @ self.transformation_matrix
                search_embeddings = self.target_embeddings
            else:
                search_embeddings = self.source_embeddings
        else:
            if not self.target_embeddings or word not in self.target_embeddings:
                return []
            
            word_vec = self.target_embeddings[word]
            search_embeddings = self.target_embeddings
        
        # Compute similarities
        similarities = []
        for other_word, other_vec in search_embeddings.items():
            if other_word != word:
                sim = self._cosine_similarity(word_vec, other_vec)
                similarities.append((other_word, sim))
        
        # Sort and return top k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:k]
    
    @staticmethod
    def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))
    
    def save(self, filepath: str):
        """Save embeddings to file."""
        data = {
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "embedding_dim": self.embedding_dim,
            "method": self.method,
            "source_embeddings": self.source_embeddings,
            "target_embeddings": self.target_embeddings,
            "transformation_matrix": self.transformation_matrix
        }
        np.save(filepath, data, allow_pickle=True)
        logger.info(f"Saved embeddings to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> "BilingualEmbedding":
        """Load embeddings from file."""
        data = np.load(filepath, allow_pickle=True).item()
        
        embedding = cls(
            source_lang=data["source_lang"],
            target_lang=data["target_lang"],
            embedding_dim=data["embedding_dim"],
            method=data["method"]
        )
        
        embedding.source_embeddings = data["source_embeddings"]
        embedding.target_embeddings = data["target_embeddings"]
        embedding.transformation_matrix = data["transformation_matrix"]
        
        logger.info(f"Loaded embeddings from {filepath}")
        return embedding
