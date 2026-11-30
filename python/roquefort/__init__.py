"""roquefort — a Pythonic wrapper for the rust-bio bioinformatics library.

This package exposes rust-bio's pattern matching, alignment, and (over time)
data structure, IO and statistics algorithms through a Pythonic API.

Sequences are accepted as ``bytes``, ``bytearray``, ``memoryview`` or NumPy
arrays of ``uint8``. All algorithms raise :class:`ValueError` on invalid input
(e.g. empty or over-long patterns) instead of panicking.
"""

from ._roquefort import (
    Aligner,
    Alignment,
    BandedAligner,
    BNDM,
    BOM,
    Horspool,
    KMP,
    Myers,
    MyersBuilder,
    POAAligner,
    PoaAlignment,
    Scoring,
    ShiftAnd,
    SparseAlignmentResult,
    Ukkonen,
    bounded_levenshtein,
    expand_kmer_matches,
    find_kmer_matches,
    hamming,
    hash_kmers,
    lcskpp,
    levenshtein,
    sdpkpp,
    sdpkpp_union_lcskpp_path,
    simd_hamming,
    simd_levenshtein,
)

__version__ = "0.1.0"

__all__ = [
    # Pattern matching
    "BNDM",
    "BOM",
    "Horspool",
    "KMP",
    "Myers",
    "MyersBuilder",
    "ShiftAnd",
    "Ukkonen",
    # Alignment
    "Aligner",
    "Alignment",
    "BandedAligner",
    "POAAligner",
    "PoaAlignment",
    "Scoring",
    "SparseAlignmentResult",
    "bounded_levenshtein",
    "expand_kmer_matches",
    "find_kmer_matches",
    "hamming",
    "hash_kmers",
    "lcskpp",
    "levenshtein",
    "sdpkpp",
    "sdpkpp_union_lcskpp_path",
    "simd_hamming",
    "simd_levenshtein",
]
