"""Core modules for bilingual embedding generation."""

# Config and base classes are lightweight — no circular-import risk.
from bilingual_embeddings.core.config import Config
from bilingual_embeddings.core.base import BaseEmbedding, BaseAligner

__all__ = ["Config", "EmbeddingPipeline", "BaseEmbedding", "BaseAligner"]

# EmbeddingPipeline imports from alignment/models/visualization, creating a
# circular dependency when alignment submodules import from core.base.
# Use lazy loading to break the cycle.


def __getattr__(name: str):
    if name == "EmbeddingPipeline":
        from bilingual_embeddings.core.pipeline import EmbeddingPipeline
        globals()["EmbeddingPipeline"] = EmbeddingPipeline
        return EmbeddingPipeline
    raise AttributeError(f"module 'bilingual_embeddings.core' has no attribute {name!r}")
