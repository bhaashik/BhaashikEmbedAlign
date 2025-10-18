"""
Core module for bilingual embeddings.

This module contains the core classes and functionality for creating
and managing bilingual embeddings.
"""

from .embeddings import BilingualEmbedding
from .vocabulary import Vocabulary

__all__ = ["BilingualEmbedding", "Vocabulary"]
