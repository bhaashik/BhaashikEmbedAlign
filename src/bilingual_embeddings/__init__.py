"""
BilingualEmbeddings - A toolkit for creating bilingual embeddings for less-resourced languages.

This package provides tools for:
- Processing parallel corpora
- Word alignment
- Dictionary generation
- WordNet data creation
- Comparable corpus processing
- Monolingual corpus integration
"""

__version__ = "0.1.0"
__author__ = "Bhaashik"

from .embeddings import BilingualEmbedding
from .alignment import WordAligner
from .dictionary import DictionaryGenerator
from .wordnet import WordNetCreator

__all__ = [
    "BilingualEmbedding",
    "WordAligner",
    "DictionaryGenerator",
    "WordNetCreator",
]
