"""
Unit tests for WordAligner class.
"""

import unittest
from bilingual_embeddings.alignment import WordAligner


class TestWordAligner(unittest.TestCase):
    """Test cases for WordAligner."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.parallel_sentences = [
            ("the cat sits", "el gato se sienta"),
            ("the dog runs", "el perro corre"),
            ("she reads books", "ella lee libros"),
        ]
    
    def test_initialization(self):
        """Test aligner initialization."""
        aligner = WordAligner(method="statistical")
        
        self.assertEqual(aligner.method, "statistical")
        self.assertEqual(len(aligner.translation_probs), 0)
    
    def test_train_statistical(self):
        """Test statistical alignment training."""
        aligner = WordAligner(method="statistical")
        aligner.train_statistical(
            parallel_sentences=self.parallel_sentences,
            iterations=3
        )
        
        self.assertGreater(len(aligner.translation_probs), 0)
    
    def test_align_sentence_pair(self):
        """Test aligning a sentence pair."""
        aligner = WordAligner(method="statistical")
        aligner.train_statistical(
            parallel_sentences=self.parallel_sentences,
            iterations=3
        )
        
        alignments = aligner.align_sentence_pair(
            "the cat sits",
            "el gato se sienta",
            threshold=0.05
        )
        
        self.assertIsInstance(alignments, list)
    
    def test_get_best_translations(self):
        """Test getting best translations."""
        aligner = WordAligner(method="statistical")
        aligner.train_statistical(
            parallel_sentences=self.parallel_sentences,
            iterations=3
        )
        
        translations = aligner.get_best_translations("the", k=3, min_prob=0.01)
        
        self.assertIsInstance(translations, list)


if __name__ == "__main__":
    unittest.main()
