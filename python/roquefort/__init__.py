"""roquefort — a Pythonic wrapper for the rust-bio bioinformatics library.

This package exposes rust-bio's pattern matching, alignment, and (over time)
data structure, IO and statistics algorithms through a Pythonic API.

Sequences are accepted as ``str`` (ASCII-validated), ``bytes``, ``bytearray``,
``memoryview`` or NumPy arrays of ``uint8``. Results derived from a
user-supplied sequence echo the argument's kind: ``str`` in → ``str`` out,
buffer in → ``bytes`` out. All algorithms raise :class:`ValueError` on
invalid input (e.g. empty or over-long patterns) instead of panicking.
"""

from ._roquefort import (
    BedRecord,
    BedReader,
    BedWriter,
    BedpeRecord,
    BedpeReader,
    BedpeWriter,
    FastaRecord,
    FastaReader,
    FastaWriter,
    FastqRecord,
    FastqReader,
    FastqWriter,
    FastxRecord,
    FastxReader,
    GffRecord,
    GffReader,
    GffWriter,
    NewickTree,
    Aligner,
    AnnotationEntry,
    AnnotMap,
    ArrayBackedIntervalTree,
    Alphabet,
    BackwardSearchResult,
    BiInterval,
    BitEnc,
    InterpolationTable,
    MaxBitTree,
    SmallInts,
    SumBitTree,
    ExactMatch,
    FMIndex,
    FMDIndex,
    Interval,
    IntervalEntry,
    IntervalTree,
    Match,
    Occ,
    QGramIndex,
    RankSelect,
    SampledSuffixArray,
    Smem,
    WaveletMatrix,
    bwt,
    bwtfind,
    invert_bwt,
    less,
    sampled_suffix_array,
    shortest_unique_substrings,
    lcp,
    suffix_array,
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
    BayesFactor,
    DNAMotif,
    HMM,
    NnTable,
    Orf,
    OrfFinder,
    ProtMotif,
    ScoredPos,
    TmNnParams,
    DeTable,
    combinations,
    combinations_with_repl,
    scaled_combinations,
    expected_fdr,
    gc_content,
    gc3_content,
    tm_nn,
    blosum30,
    blosum45,
    blosum62,
    pam40,
    pam120,
    pam200,
    pam250,
    dna_alphabet,
    dna_n_alphabet,
    dna_iupac_alphabet,
    rna_alphabet,
    rna_n_alphabet,
    rna_iupac_alphabet,
    protein_alphabet,
    protein_iupac_alphabet,
    dna_complement,
    dna_revcomp,
    dna_iupac_mask,
    rna_complement,
    rna_revcomp,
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
    # IO
    "BedRecord",
    "BedReader",
    "BedWriter",
    "BedpeRecord",
    "BedpeReader",
    "BedpeWriter",
    "FastaRecord",
    "FastaReader",
    "FastaWriter",
    "FastqRecord",
    "FastqReader",
    "FastqWriter",
    "FastxRecord",
    "FastxReader",
    "FastxWriter",
    "GffRecord",
    "GffReader",
    "GffWriter",
    "NewickTree",
    # Data structures
    "AnnotationEntry",
    "AnnotMap",
    "ArrayBackedIntervalTree",
    "Alphabet",
    "BackwardSearchResult",
    "BiInterval",
    "BitEnc",
    "InterpolationTable",
    "MaxBitTree",
    "SmallInts",
    "SumBitTree",
    "ExactMatch",
    "FMIndex",
    "FMDIndex",
    "Interval",
    "IntervalEntry",
    "IntervalTree",
    "Match",
    "Occ",
    "QGramIndex",
    "RankSelect",
    "SampledSuffixArray",
    "Smem",
    "WaveletMatrix",
    "bwt",
    "bwtfind",
    "invert_bwt",
    "less",
    "sampled_suffix_array",
    "shortest_unique_substrings",
    "lcp",
    "suffix_array",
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
    # Stats
    "BayesFactor",
    "HMM",
    "combinations",
    "combinations_with_repl",
    "scaled_combinations",
    "expected_fdr",
    # Sequence analysis
    "Orf",
    "OrfFinder",
    "NnTable",
    "DeTable",
    "TmNnParams",
    "gc_content",
    "gc3_content",
    "tm_nn",
    # Scores
    "blosum30",
    "blosum45",
    "blosum62",
    "pam40",
    "pam120",
    "pam200",
    "pam250",
    # PSSM
    "DNAMotif",
    "ProtMotif",
    "ScoredPos",
    # Alphabets (phase 5 additions)
    "dna_alphabet",
    "dna_n_alphabet",
    "dna_iupac_alphabet",
    "rna_alphabet",
    "rna_n_alphabet",
    "rna_iupac_alphabet",
    "protein_alphabet",
    "protein_iupac_alphabet",
    "dna_complement",
    "dna_revcomp",
    "dna_iupac_mask",
    "rna_complement",
    "rna_revcomp",
]


class FastxWriter:
    """Write FASTA/FASTQ records to a file (FastX format).

    rust-bio does not ship a FastX writer, so this delegates to the FASTA
    and FASTQ writers. Records without quality scores are written as FASTA;
    records with quality scores are written as FASTQ. Mixing the two kinds
    in one writer raises :class:`ValueError`.

    The writer is context-managed; use it as::

        with FastxWriter("out.fx") as writer:
            writer.write(record)
    """

    def __init__(self, path):
        self._path = path
        self._closed = False
        self._fasta_writer = None
        self._fastq_writer = None

    def write(self, record):
        """Write a :class:`FastxRecord` to the file."""
        if self._closed:
            raise ValueError("writer is closed")
        if not isinstance(record, FastxRecord):
            raise TypeError("write() expects a FastxRecord")
        if record.kind == "fastq":
            if self._fasta_writer is not None:
                raise ValueError("cannot mix FASTA and FASTQ records in one FastxWriter")
            if self._fastq_writer is None:
                self._fastq_writer = FastqWriter(self._path)
            self._fastq_writer.write(record.id, record.desc, record.seq, record.qual)
        else:
            if self._fastq_writer is not None:
                raise ValueError("cannot mix FASTA and FASTQ records in one FastxWriter")
            if self._fasta_writer is None:
                self._fasta_writer = FastaWriter(self._path)
            self._fasta_writer.write(record.id, record.desc, record.seq)

    def flush(self):
        """Flush the underlying writer."""
        if self._closed:
            raise ValueError("writer is closed")
        if self._fasta_writer is not None:
            self._fasta_writer.flush()
        if self._fastq_writer is not None:
            self._fastq_writer.flush()

    def close(self):
        """Close the underlying writer(s)."""
        if not self._closed:
            if self._fasta_writer is not None:
                self._fasta_writer.close()
            if self._fastq_writer is not None:
                self._fastq_writer.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
