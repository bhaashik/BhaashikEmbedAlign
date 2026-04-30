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

__version__ = "3.0.0"
__author__ = "Bhaashik Project"

__all__ = ["Config", "EmbeddingPipeline"]


def __getattr__(name: str):
    if name == "Config":
        from bilingual_embeddings.core.config import Config
        globals()["Config"] = Config
        return Config
    if name == "EmbeddingPipeline":
        from bilingual_embeddings.core.pipeline import EmbeddingPipeline
        globals()["EmbeddingPipeline"] = EmbeddingPipeline
        return EmbeddingPipeline
    raise AttributeError(f"module 'bilingual_embeddings' has no attribute {name!r}")
