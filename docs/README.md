# roquefort

A Pythonic wrapper for the [rust-bio](https://github.com/rust-bio/rust-bio) bioinformatics library.  (Note: currently, `Cargo.toml` points at my repo at `https://github.com/hervold/rust-bio.git`)

`roquefort` exposes rust-bio's algorithms and data structures through a
Pythonic API built with [PyO3](https://pyo3.rs/) and [maturin](https://www.maturin.rs/).

Why "roquefort?"  Monty Python's Cheese Shop skit, a rust is a fungus, so blue cheese, and all of that is biology - I dunno, man.

## Status

Currently wrapped:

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
- **Stats**: discrete-emission HMM (`HMM` with `viterbi`/`forward`/`backward`/
  `baum_welch`), combinatorics (`combinations`, `combinations_with_repl`,
  `scaled_combinations`), Bayesian statistics (`BayesFactor`, `expected_fdr`)
- **Sequence analysis**: GC content (`gc_content`, `gc3_content`), ORF finding
  (`OrfFinder`, `Orf`), nearest-neighbor melting temperature (`tm_nn`,
  `TmNnParams`)
- **Scores**: PAM/BLOSUM tables (`blosum30`, `blosum45`, `blosum62`, `pam40`,
  `pam120`, `pam200`, `pam250`)
- **PSSM**: `DNAMotif`/`ProtMotif` matching (`score`, `info_content`,
  `degenerate_consensus`)
- **Alphabets**: DNA/RNA/protein alphabets (`dna_alphabet`, `rna_alphabet`,
  `protein_alphabet`, ...) with IUPAC handling (`dna_complement`, `dna_revcomp`,
  `rna_revcomp`, `dna_iupac_mask`)

Shipped in v0.1.0: hand-written type stubs (PEP 561) and NumPy-native returns
for the stats algorithms.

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

## Stats

```python
from roquefort import HMM, BayesFactor, expected_fdr

# Discrete-emission HMM
hmm = HMM(
    [[0.5, 0.5], [0.4, 0.6]],
    [[0.2, 0.3, 0.3, 0.2], [0.3, 0.2, 0.2, 0.3]],
    [0.5, 0.5],
)
path, log_prob = hmm.viterbi([2, 2, 1, 0, 1, 3, 2, 0, 0])

# forward/backward return a (time x state) float64 array and the log probability
table, log_prob = hmm.forward([2, 2, 1, 0, 1, 3, 2, 0, 0])

# baum_welch returns (pi, transitions, observations, ends) as float64 arrays
pi, transitions, observations, ends = hmm.baum_welch([2, 2, 1, 0, 1, 3, 2, 0, 0])

# Bayesian statistics
bf = BayesFactor(0.5, 0.1)
print(bf.value, bf.evidence_kass_raftery())  # 5.0 positive
print(expected_fdr([0.1, 0.0, 0.25]))  # 1-D float64 array
```

`forward`/`backward` return a `[time × state]` array on the **linear scale**
(values are not log-transformed); the second element is the log-likelihood of
the sequence. `baum_welch` returns initial probabilities, transition rows,
observation rows and end probabilities on the **linear scale** (one column per
distinct observation in the sequence). `viterbi` returns the Viterbi path and
the log-probability, as before.

## Sequence analysis

```python
from roquefort import OrfFinder, TmNnParams, gc_content, tm_nn

print(gc_content(b"ACGTACGT"))  # 0.5
print(tm_nn(b"CGTTCCAAAGATGTGGGCATGAGCTTAC"))  # ~60.32

finder = OrfFinder(["ATG"], ["TAA", "TAG", "TGA"], 30)
for orf in finder.find_all(b"AAATGCAAACGTTAATGCAAACAAATGAAATATAA" + b"A" * 20):
    print(orf.start, orf.end, orf.length())
```

## Scores

```python
from roquefort import blosum62, pam40

print(blosum62("H", "H"))  # 8
print(pam40("A", "*"))    # -15
```

## PSSM

```python
from roquefort import DNAMotif

motif = DNAMotif.from_seqs([b"ATGC", b"ATGC"])
print(motif.info_content(), motif.degenerate_consensus())
print(motif.score(b"GGGGATGCGGGG").loc)  # 4
```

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

## Type stubs

`roquefort` ships hand-written type stubs (`_roquefort.pyi`, `__init__.pyi`)
plus a `py.typed` marker (PEP 561), so type checkers (mypy, pyright) understand
the API without any extra configuration. Sequences are accepted as `bytes`,
`bytearray`, `memoryview` or NumPy `uint8` arrays.

## Testing

```bash
python -m pytest
```

The test suite mirrors the Rust tests one-to-one (same names, same assertions).
Benchmarks and fuzzing are not re-implemented at the Python level — they live
in the upstream [rust-bio](https://github.com/rust-bio/rust-bio) repository;
Python tests cover behavior, not performance.

## Releases

Releases are cut by pushing a `v*` tag; the release workflow
(`.github/workflows/release.yml`) builds the abi3 wheel, verifies the tag
matches `pyproject.toml`, and publishes to PyPI. Versioning follows
[Semantic Versioning](https://semver.org/); see `CHANGELOG.md`.

## License

MIT
