"""
BilingualEmbeddings - A framework for creating bilingual embeddings.

This package provides tools and methods for creating bilingual embeddings
for relatively less resource languages using parallel corpus, word alignment,
comparable corpus, monolingual corpora and other resources.
"""

__version__ = "0.1.0"
__author__ = "Bhaashik Team"

from .core.embeddings import BilingualEmbedding
from .core.vocabulary import Vocabulary
from .alignment.aligner import WordAligner
from .models.embedding_model import EmbeddingModel

__all__ = [
    "BilingualEmbedding",
    "Vocabulary",
    "WordAligner",
    "EmbeddingModel",
]
