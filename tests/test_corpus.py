"""
Unit tests for corpus processing utilities.
"""

import unittest
import tempfile
import os
from bilingual_embeddings.corpus import (
    ParallelCorpusReader,
    MonolingualCorpusReader,
    preprocess_text,
    tokenize
)


class TestCorpusReaders(unittest.TestCase):
    """Test cases for corpus readers."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create temporary files
        self.temp_dir = tempfile.mkdtemp()
        
        # Source file
        self.src_file = os.path.join(self.temp_dir, "source.txt")
        with open(self.src_file, "w", encoding="utf-8") as f:
            f.write("the cat sits\n")
            f.write("the dog runs\n")
            f.write("she reads books\n")
        
        # Target file
        self.tgt_file = os.path.join(self.temp_dir, "target.txt")
        with open(self.tgt_file, "w", encoding="utf-8") as f:
            f.write("el gato se sienta\n")
            f.write("el perro corre\n")
            f.write("ella lee libros\n")
    
    def tearDown(self):
        """Clean up test files."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_parallel_corpus_reader(self):
        """Test reading parallel corpus."""
        reader = ParallelCorpusReader(self.src_file, self.tgt_file)
        sentences = reader.read_sentences()
        
        self.assertEqual(len(sentences), 3)
        self.assertEqual(sentences[0][0], "the cat sits")
        self.assertEqual(sentences[0][1], "el gato se sienta")
    
    def test_monolingual_corpus_reader(self):
        """Test reading monolingual corpus."""
        reader = MonolingualCorpusReader(self.src_file)
        sentences = reader.read_sentences()
        
        self.assertEqual(len(sentences), 3)
        self.assertEqual(sentences[0], "the cat sits")
    
    def test_preprocess_text(self):
        """Test text preprocessing."""
        text = "Hello, World!"
        processed = preprocess_text(text, lowercase=True, remove_punctuation=True)
        
        self.assertEqual(processed, "hello world")
    
    def test_tokenize(self):
        """Test tokenization."""
        text = "hello world"
        tokens = tokenize(text, method="simple")
        
        self.assertEqual(tokens, ["hello", "world"])


if __name__ == "__main__":
    unittest.main()
