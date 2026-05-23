"""Bhaashik namespace package.

This project participates in the shared ``bhaashik.*`` namespace used across
the Bhaashik ecosystem. Individual projects extend this namespace without
relying on a monorepo layout.
"""

from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)
