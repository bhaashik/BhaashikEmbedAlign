"""
Unit tests for BilingualEmbedding class.
"""

import pytest
import numpy as np
from bilingual_embeddings import BilingualEmbedding


class TestBilingualEmbedding:
    """Test suite for BilingualEmbedding class."""
    
    def test_initialization(self):
        """Test proper initialization of BilingualEmbedding."""
        embedding = BilingualEmbedding('en', 'hi', embedding_dim=100)
        assert embedding.source_lang == 'en'
        assert embedding.target_lang == 'hi'
        assert embedding.embedding_dim == 100
        assert embedding.source_embeddings is None
        assert embedding.target_embeddings is None
    
    def test_load_embeddings(self):
        """Test loading embeddings."""
        embedding = BilingualEmbedding('en', 'hi', embedding_dim=50)
        
        source_vocab = {'hello': 0, 'world': 1}
        target_vocab = {'नमस्ते': 0, 'दुनिया': 1}
        source_embeddings = np.random.randn(2, 50)
        target_embeddings = np.random.randn(2, 50)
        
        embedding.load_embeddings(
            source_embeddings=source_embeddings,
            target_embeddings=target_embeddings,
            source_vocab=source_vocab,
            target_vocab=target_vocab
        )
        
        assert embedding.source_embeddings is not None
        assert embedding.target_embeddings is not None
        assert len(embedding.source_vocab) == 2
        assert len(embedding.target_vocab) == 2
    
    def test_load_embeddings_dimension_mismatch(self):
        """Test that dimension mismatch raises ValueError."""
        embedding = BilingualEmbedding('en', 'hi', embedding_dim=50)
        
        source_vocab = {'hello': 0}
        target_vocab = {'नमस्ते': 0}
        source_embeddings = np.random.randn(1, 50)
        target_embeddings = np.random.randn(1, 100)  # Different dimension
        
        with pytest.raises(ValueError):
            embedding.load_embeddings(
                source_embeddings=source_embeddings,
                target_embeddings=target_embeddings,
                source_vocab=source_vocab,
                target_vocab=target_vocab
            )
    
    def test_get_source_vector(self):
        """Test getting source word vector."""
        embedding = BilingualEmbedding('en', 'hi', embedding_dim=50)
        
        source_vocab = {'hello': 0, 'world': 1}
        target_vocab = {'नमस्ते': 0, 'दुनिया': 1}
        source_embeddings = np.random.randn(2, 50)
        target_embeddings = np.random.randn(2, 50)
        
        embedding.load_embeddings(
            source_embeddings=source_embeddings,
            target_embeddings=target_embeddings,
            source_vocab=source_vocab,
            target_vocab=target_vocab
        )
        
        vec = embedding.get_source_vector('hello')
        assert vec is not None
        assert vec.shape == (50,)
        
        # Test non-existent word
        vec = embedding.get_source_vector('nonexistent')
        assert vec is None
    
    def test_compute_similarity(self):
        """Test computing cross-lingual similarity."""
        embedding = BilingualEmbedding('en', 'hi', embedding_dim=50)
        
        source_vocab = {'hello': 0}
        target_vocab = {'नमस्ते': 0}
        
        # Create similar vectors
        source_embeddings = np.array([[1.0] + [0.0] * 49])
        target_embeddings = np.array([[0.9] + [0.1] * 49])
        
        embedding.load_embeddings(
            source_embeddings=source_embeddings,
            target_embeddings=target_embeddings,
            source_vocab=source_vocab,
            target_vocab=target_vocab
        )
        
        similarity = embedding.compute_similarity('hello', 'नमस्ते')
        assert similarity is not None
        assert 0 <= similarity <= 1
    
    def test_find_nearest_neighbors(self):
        """Test finding nearest neighbors."""
        embedding = BilingualEmbedding('en', 'hi', embedding_dim=50)
        
        source_vocab = {'hello': 0, 'world': 1}
        target_vocab = {'नमस्ते': 0, 'दुनिया': 1, 'अन्य': 2}
        source_embeddings = np.random.randn(2, 50)
        target_embeddings = np.random.randn(3, 50)
        
        embedding.load_embeddings(
            source_embeddings=source_embeddings,
            target_embeddings=target_embeddings,
            source_vocab=source_vocab,
            target_vocab=target_vocab
        )
        
        neighbors = embedding.find_nearest_neighbors('hello', k=2)
        assert len(neighbors) == 2
        assert all(isinstance(word, str) for word, _ in neighbors)
        assert all(isinstance(score, float) for _, score in neighbors)
