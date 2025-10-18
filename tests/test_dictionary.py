"""
Unit tests for DictionaryGenerator class.
"""

import unittest
from bilingual_embeddings.alignment import WordAligner
from bilingual_embeddings.dictionary import DictionaryGenerator


class TestDictionaryGenerator(unittest.TestCase):
    """Test cases for DictionaryGenerator."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.parallel_sentences = [
            ("the cat sits", "el gato se sienta"),
            ("the dog runs", "el perro corre"),
            ("she reads books", "ella lee libros"),
        ]
    
    def test_initialization(self):
        """Test generator initialization."""
        generator = DictionaryGenerator(method="alignment")
        
        self.assertEqual(generator.method, "alignment")
        self.assertEqual(len(generator.dictionary), 0)
    
    def test_generate_from_alignment(self):
        """Test dictionary generation from alignment."""
        # Train aligner first
        aligner = WordAligner(method="statistical")
        aligner.train_statistical(
            parallel_sentences=self.parallel_sentences,
            iterations=3
        )
        
        # Generate dictionary
        generator = DictionaryGenerator(method="alignment")
        generator.generate_from_alignment(
            aligner=aligner,
            min_confidence=0.01,
            top_k=3
        )
        
        self.assertGreater(len(generator.dictionary), 0)
    
    def test_get_translations(self):
        """Test getting translations."""
        generator = DictionaryGenerator()
        generator.add_entry("cat", "gato", 0.9)
        generator.add_entry("cat", "gata", 0.1)
        
        translations = generator.get_translations("cat", k=2)
        
        self.assertEqual(len(translations), 2)
        self.assertEqual(translations[0][0], "gato")
    
    def test_add_entry(self):
        """Test manually adding dictionary entries."""
        generator = DictionaryGenerator()
        generator.add_entry("hello", "hola", 1.0)
        
        self.assertIn("hello", generator.dictionary)
        self.assertEqual(generator.dictionary["hello"][0], ("hola", 1.0))


if __name__ == "__main__":
    unittest.main()
