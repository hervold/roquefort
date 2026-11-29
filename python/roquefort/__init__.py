"""roquefort — a Pythonic wrapper for the rust-bio bioinformatics library.

This package exposes rust-bio's pattern matching algorithms (and, over time,
alignment, data structures, IO, and statistics) through a Pythonic API.

Sequences are accepted as ``bytes``, ``bytearray``, ``memoryview`` or NumPy
arrays of ``uint8``. All algorithms raise :class:`ValueError` on invalid input
(e.g. empty or over-long patterns) instead of panicking.
"""

from ._roquefort import (
    BNDM,
    BOM,
    Horspool,
    KMP,
    Myers,
    MyersBuilder,
    ShiftAnd,
    Ukkonen,
)

__version__ = "0.1.0"

__all__ = [
    "BNDM",
    "BOM",
    "Horspool",
    "KMP",
    "Myers",
    "MyersBuilder",
    "ShiftAnd",
    "Ukkonen",
]
