"""
BilingualEmbeddings - A framework for creating bilingual embeddings for less-resourced languages.

This package provides tools for:
- Processing parallel corpora, comparable corpora, and monolingual data
- Word alignment and embedding generation
- Adversarial alignment (MUSE-style) for unsupervised cross-lingual mapping
- Dictionary creation and WordNet data generation
- Language identification and corpus cleaning
- Corpus repair for mixed-up parallel corpora
- Word sense disambiguation
- Visualization of embeddings and alignments
- Integration with Java projects and Django web applications
"""

__version__ = "0.1.0"
__author__ = "Bhaashik Project"

from bilingual_embeddings.core.config import Config
from bilingual_embeddings.core.pipeline import EmbeddingPipeline

__all__ = ["Config", "EmbeddingPipeline"]
