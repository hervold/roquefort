# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-02

Initial release.

### Added

- **Pattern matching**: KMP, Horspool, ShiftAnd, BOM, BNDM, Ukkonen, Myers
  (plus `MyersBuilder` for ambiguity/wildcard support)
- **Alignment**: pairwise (`Aligner`), banded (`BandedAligner`), partial-order
  (`POAAligner`), sparse k-mer DP (`lcskpp`, `sdpkpp`, `sdpkpp_union_lcskpp_path`,
  `expand_kmer_matches`), and distance functions (`hamming`, `simd_hamming`,
  `levenshtein`, `simd_levenshtein`, `bounded_levenshtein`, `find_kmer_matches`,
  `hash_kmers`)
- **Data structures**: suffix arrays (`suffix_array`, `lcp`, `SampledSuffixArray`,
  `shortest_unique_substrings`), BWT (`bwt`, `invert_bwt`, `less`, `bwtfind`, `Occ`),
  `FMIndex`/`FMDIndex`, `WaveletMatrix`, `RankSelect`, bit trees (`MaxBitTree`,
  `SumBitTree`), `BitEnc`, `InterpolationTable`, interval trees (`IntervalTree`,
  `ArrayBackedIntervalTree`), `QGramIndex`, `AnnotMap`, `SmallInts`, `Alphabet`
- **IO**: FASTA/FASTQ/FASTX readers and writers (`FastaReader`, `FastqReader`,
  `FastxReader`, `FastaWriter`, `FastqWriter`, `FastxWriter`), GFF (`GffReader`,
  `GffWriter`), BED/BEDPE (`BedReader`, `BedpeReader`, `BedWriter`, `BedpeWriter`),
  Newick trees (`NewickTree`)
- **Stats**: discrete-emission HMM (`HMM` with `viterbi`/`forward`/`backward`/
  `baum_welch`), combinatorics (`combinations`, `combinations_with_repl`,
  `scaled_combinations`), Bayesian statistics (`BayesFactor`, `expected_fdr`)
- **Sequence analysis**: GC content (`gc_content`, `gc3_content`), ORF finding
  (`OrfFinder`, `Orf`), nearest-neighbor melting temperature (`tm_nn`, `TmNnParams`)
- **Scores**: PAM/BLOSUM tables (`blosum30`, `blosum45`, `blosum62`, `pam40`,
  `pam120`, `pam200`, `pam250`)
- **PSSM**: `DNAMotif`/`ProtMotif` matching (`score`, `info_content`,
  `degenerate_consensus`)
- **Alphabets**: DNA/RNA/protein alphabets (`dna_alphabet`, `rna_alphabet`,
  `protein_alphabet`, ...) with IUPAC handling (`dna_complement`, `dna_revcomp`,
  `rna_revcomp`, `dna_iupac_mask`)
- **Type stubs**: hand-written `.pyi` files with a `py.typed` marker (PEP 561)
- **NumPy-native returns**: `expected_fdr` returns a 1-D `float64` array;
  `HMM.forward`/`backward` return a `([time × state] float64 array, log-probability)`
  tuple; `HMM.baum_welch` returns `(pi, transitions, observations, ends)` as NumPy
  arrays (initial/transition/observation rows are on a linear scale)

