"""Compatibility alias for :mod:`biembed`.

Use ``biembed`` for new code. This module exists only to preserve the more
explicit underscore variant during the refactor.
"""

import biembed as _biembed

from biembed import *  # noqa: F401,F403
from biembed import __author__, __version__

__path__ = _biembed.__path__
