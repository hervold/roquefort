# roquefort

A Pythonic wrapper for the [rust-bio](https://github.com/rust-bio/rust-bio) bioinformatics library.

`roquefort` exposes rust-bio's algorithms and data structures through a
Pythonic API built with [PyO3](https://pyo3.rs/) and [maturin](https://www.maturin.rs/).

## Status

Early development. Currently wrapped:

- **Pattern matching**: KMP, Horspool, ShiftAnd, BOM, BNDM, Ukkonen, Myers
  (plus `MyersBuilder` for ambiguity/wildcard support)
- **Alignment**: pairwise (`Aligner`), banded (`BandedAligner`), partial-order
  (`POAAligner`), sparse k-mer DP (`lcskpp`, `sdpkpp`, ...), and distance
  functions (`hamming`, `levenshtein`, ...)
- **Data structures**: suffix arrays (`suffix_array`, `lcp`, `SampledSuffixArray`),
  BWT (`bwt`, `invert_bwt`, `less`, `bwtfind`, `Occ`), `FMIndex`/`FMDIndex`,
  `WaveletMatrix`, `RankSelect`, bit trees (`MaxBitTree`, `SumBitTree`),
  `BitEnc`, `InterpolationTable`, interval trees (`IntervalTree`,
  `ArrayBackedIntervalTree`), `QGramIndex`, `AnnotMap`, `SmallInts`, `Alphabet`
- **IO**: FASTA/FASTQ/FASTX readers and writers (`FastaReader`, `FastqReader`,
  `FastxReader`, `FastaWriter`, `FastqWriter`, `FastxWriter`), GFF (`GffReader`,
  `GffWriter`), BED/BEDPE (`BedReader`, `BedpeReader`, `BedWriter`, `BedpeWriter`),
  Newick trees (`NewickTree`)

Planned: statistics.

## Installation

Requires Python 3.11+. The wheel is built as a single abi3 wheel
(`cp311-abi3`), so it works on any CPython >= 3.11.

```bash
pip install maturin
maturin develop
```

## Usage

```python
from roquefort import Myers, KMP

# Exact matching
kmp = KMP(b"abbab")
print(kmp.find_all(b"aaaaabbabbbbbbbabbab"))  # [4, 15]

# Approximate matching (edit distance up to 2)
myers = Myers(b"TCCTAGGGC")
print(myers.find_all_end(b"CGGTCCTGAGGGATTAGCAC", 2))  # [(11, 2), (12, 2)]
```

Sequences may be `bytes`, `bytearray`, `memoryview` or NumPy arrays of `uint8`.

## Alignment

```python
from roquefort import Aligner, Scoring, hamming, levenshtein

scoring = Scoring.match_mismatch(match_score=1, mismatch_score=-1, gap_open=-5, gap_extend=-1)
aligner = Aligner(scoring)
alignment = aligner.global_(b"ACCGTGGAT", b"AAAAACCGTTGAT")
print(alignment.score)      # -1
print(alignment.x)          # b'----ACCGTGGAT'
print(alignment.y)          # b'AAAAACCGTTGAT'
print(alignment.operations) # [('del', None), ...]

# Distances
hamming(b"GTCTGCATGCG", b"TTTAGCTAGCG")  # 5
levenshtein(b"ACCGTGGAT", b"AAAAACCGTTGAT")  # 5
```

`Alignment` results expose `.score`, `.x`, `.y` (aligned strings with `-` gaps),
`.operations`, `.path()`, `.cigar(hard_clip=False)`, `.pretty(ncol)` and start/end
positions. `BandedAligner` is the same API with a k-mer band (much faster for long
sequences). `POAAligner` builds a partial-order graph from a reference and aligns
queries against it; see the docstrings for the chainable API.

Invalid input (empty or over-long patterns, empty text, no matches) raises
`ValueError` instead of panicking. Note that with abi3, pyo3 does not support
subclassing native exceptions, so built-in exceptions are used throughout.

## IO

```python
from roquefort import FastaReader, FastaWriter, GffReader, NewickTree

# Read records from a path (or an in-memory buffer)
records = FastaReader("example.fasta").records()
for record in records:
    print(record.id, record.desc, record.seq)

# Write records
with FastaWriter("out.fasta") as writer:
    writer.write(records[0])

# GFF attributes come back as {key: [values]}
gff = GffReader("example.gff").records()
print(gff[0].attributes)  # {'ID': ['PRO_0000148105'], 'Note': ['ATP-dependent protease subunit HslV']}

# Newick trees
tree = NewickTree.from_file("tree.nwk")
print(tree.num_nodes(), tree.taxa(), tree.root())
```

Readers accept either a path (`str` or `pathlib.Path`) or a buffer-protocol
object (`bytes`, `bytearray`, `memoryview`, NumPy arrays, ...). Writers are
path-only and flush on `close()` (or on context-manager exit).

## Testing

```bash
python -m pytest
```

## License

MIT
