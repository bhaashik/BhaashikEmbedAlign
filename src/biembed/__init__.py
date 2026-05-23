"""Canonical public namespace for the bilingual embeddings framework.

This alias keeps the implementation in :mod:`bilingual_embeddings` while
presenting a shorter, more mnemonic package name for the Bhaashik ecosystem.

Backward compatibility:
    - ``bilingual_embeddings`` remains importable.
    - ``bi_embed`` is provided as an alternate alias.
"""

from __future__ import annotations

from pathlib import Path

from bilingual_embeddings import __author__, __version__  # lightweight — strings only

__all__ = ["Config", "EmbeddingPipeline", "__author__", "__version__"]

# Reuse the implementation tree for submodule discovery.
_LEGACY_PACKAGE_DIR = Path(__file__).resolve().parents[1] / "bilingual_embeddings"
__path__ = [str(_LEGACY_PACKAGE_DIR)]


def __getattr__(name: str):
    if name in ("Config", "EmbeddingPipeline"):
        from bilingual_embeddings.core.config import Config as _Config
        from bilingual_embeddings.core.pipeline import EmbeddingPipeline as _Pipeline
        g = globals()
        g["Config"] = _Config
        g["EmbeddingPipeline"] = _Pipeline
        return g[name]
    raise AttributeError(f"module 'biembed' has no attribute {name!r}")
