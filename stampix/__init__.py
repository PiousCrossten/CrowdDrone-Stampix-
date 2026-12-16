"""STAMPIX: AI-driven drone system for predictive crowd safety and stampede prevention.

The package is split along the processing pipeline:

    detector  -> tracking -> density / motion -> risk -> alerts / routing -> server

Every stage except :mod:`stampix.detector` is pure NumPy so it can be unit-tested
without a GPU, model weights, or a video source.
"""

__version__ = "1.0.0"

from .config import Settings  # noqa: E402,F401
