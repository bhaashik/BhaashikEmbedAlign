"""Bhaashik-style public namespace for the bilingual embeddings framework.

The canonical implementation still lives in :mod:`bilingual_embeddings` for
backward compatibility. This namespace makes the package usable through the
shared Bhaashik framework conventions, e.g.::

    from bhaashik.embeddings import Config, EmbeddingPipeline

Subpackages are resolved from the legacy package tree so imports such as
``bhaashik.embeddings.core`` continue to work without duplicating code.
"""

from __future__ import annotations

from pathlib import Path

from bilingual_embeddings import Config, EmbeddingPipeline, __author__, __version__

__all__ = ["Config", "EmbeddingPipeline", "__author__", "__version__"]

# Reuse the legacy package tree for submodule discovery.
_LEGACY_PACKAGE_DIR = Path(__file__).resolve().parents[2] / "bilingual_embeddings"
__path__ = [str(_LEGACY_PACKAGE_DIR)]
