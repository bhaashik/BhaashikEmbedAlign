"""BhaashikKit public namespace for the bilingual embeddings framework.

Preferred import for BhaashikKit ecosystem code::

    from bhaashik.embeddings import Config, EmbeddingPipeline

Researcher/developer import (equivalent, shorter)::

    from biembed import Config, EmbeddingPipeline

Implementation/compatibility path::

    from bilingual_embeddings import Config, EmbeddingPipeline

Subpackages are resolved from the implementation tree so imports such as
``bhaashik.embeddings.core`` work without duplicating code.
"""

from __future__ import annotations

from pathlib import Path

# Only lightweight string constants are imported eagerly.
from bilingual_embeddings import __author__, __version__

__all__ = ["Config", "EmbeddingPipeline", "__author__", "__version__"]

# Reuse the implementation tree for submodule discovery.
_LEGACY_PACKAGE_DIR = Path(__file__).resolve().parents[2] / "bilingual_embeddings"
__path__ = [str(_LEGACY_PACKAGE_DIR)]


def __getattr__(name: str):
    if name in ("Config", "EmbeddingPipeline"):
        from bilingual_embeddings.core.config import Config as _Config
        from bilingual_embeddings.core.pipeline import EmbeddingPipeline as _Pipeline
        g = globals()
        g["Config"] = _Config
        g["EmbeddingPipeline"] = _Pipeline
        return g[name]
    raise AttributeError(f"module 'bhaashik.embeddings' has no attribute {name!r}")
