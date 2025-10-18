"""
Unit tests for BilingualEmbedding class.
"""

import unittest
import numpy as np
from bilingual_embeddings.embeddings import BilingualEmbedding


class TestBilingualEmbedding(unittest.TestCase):
    """Test cases for BilingualEmbedding."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.parallel_sentences = [
            ("the cat sits on the mat", "el gato se sienta en la alfombra"),
            ("the dog runs in the park", "el perro corre en el parque"),
            ("she reads a book", "ella lee un libro"),
            ("i love apples", "me encantan las manzanas"),
            ("the sun shines brightly", "el sol brilla intensamente"),
        ]
    
    def test_initialization(self):
        """Test embedding initialization."""
        embedding = BilingualEmbedding(
            source_lang="en",
            target_lang="es",
            embedding_dim=100
        )
        
        self.assertEqual(embedding.source_lang, "en")
        self.assertEqual(embedding.target_lang, "es")
        self.assertEqual(embedding.embedding_dim, 100)
        self.assertIsNone(embedding.source_embeddings)
        self.assertIsNone(embedding.target_embeddings)
    
    def test_train_from_parallel(self):
        """Test training from parallel corpus."""
        embedding = BilingualEmbedding(
            source_lang="en",
            target_lang="es",
            embedding_dim=50
        )
        
        embedding.train_from_parallel_corpus(
            parallel_sentences=self.parallel_sentences,
            window=3,
            min_count=1,
            epochs=5
        )
        
        self.assertIsNotNone(embedding.source_embeddings)
        self.assertIsNotNone(embedding.target_embeddings)
        self.assertGreater(len(embedding.source_embeddings), 0)
        self.assertGreater(len(embedding.target_embeddings), 0)
    
    def test_get_vector(self):
        """Test getting word vectors."""
        embedding = BilingualEmbedding(
            source_lang="en",
            target_lang="es",
            embedding_dim=50
        )
        
        embedding.train_from_parallel_corpus(
            parallel_sentences=self.parallel_sentences,
            window=3,
            min_count=1,
            epochs=5
        )
        
        if "cat" in embedding.source_embeddings:
            vec = embedding.get_source_vector("cat")
            self.assertIsNotNone(vec)
            self.assertEqual(vec.shape[0], 50)
    
    def test_cosine_similarity(self):
        """Test cosine similarity computation."""
        vec1 = np.array([1.0, 0.0, 0.0])
        vec2 = np.array([1.0, 0.0, 0.0])
        vec3 = np.array([0.0, 1.0, 0.0])
        
        sim1 = BilingualEmbedding._cosine_similarity(vec1, vec2)
        sim2 = BilingualEmbedding._cosine_similarity(vec1, vec3)
        
        self.assertAlmostEqual(sim1, 1.0, places=5)
        self.assertAlmostEqual(sim2, 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
