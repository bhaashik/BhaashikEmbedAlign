"""Compatibility alias for :mod:`biembed`.

Use ``biembed`` for new code. This module exists only to preserve the more
explicit underscore variant during the refactor.
"""

import biembed as _biembed

from biembed import __author__, __version__

__all__ = ["Config", "EmbeddingPipeline", "__author__", "__version__"]
__path__ = _biembed.__path__


def __getattr__(name: str):
    if name in ("Config", "EmbeddingPipeline"):
        value = getattr(_biembed, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'bi_embed' has no attribute {name!r}")
