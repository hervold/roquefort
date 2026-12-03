# roquefort — plan

A Pythonic wrapper for [rust-bio](https://github.com/rust-bio/rust-bio),
built with [PyO3](https://pyo3.rs/) and [maturin](https://www.maturin.rs/).

This document describes the project goals, the design conventions, the
current state, and the rollout plan. It is a living document — update it as
decisions are made and phases land.

## Goals

1. Expose rust-bio's algorithms and data structures to Python with an API
   that feels native to Python, not a mechanical transliteration of the Rust
   API.
2. Be fully tested: the Python test suite mirrors the Rust test suite,
   so behavior can be trusted to match rust-bio.
3. Ship as a single, installable abi3 wheel (CPython >= 3.11).

## Non-goals

- Not a Python re-implementation of rust-bio. The Rust code remains the
  source of truth for all algorithms.
- Not a reimplementation of rust-htslib (SAM/BAM/CRAM) or similar.
- No C++ extensions, no per-version wheels (abi3 only).

## Design conventions

These rules apply to every module we wrap. They are the "Pythonic" part of
the project.

### API shape

- Rust structs with `Default` become keyword-only arguments with Python-style
  defaults. Example: a Rust `Options` struct with fields `gap_open`,
  `gap_extend` becomes a function signature like
  `align(x, y, *, gap_open=-1, gap_extend=-1, ...)`.
- Builder-style Rust APIs (e.g. `MyersBuilder`) become Python classes with
  fluent or chainable methods.
- Rust generics are concretized (e.g. Myers is always `u64`, max 64 symbols);
  the Python API never exposes a type parameter.
- Rust iterators become eager lists in v1 (simple, predictable). If a module
  needs true lazy iteration later, expose it as an iterator protocol
  (`__iter__`/`__next__`) — but not by default.
- Rust `Result<T, E>` becomes exceptions. Invalid input raises `ValueError`;
  type/argument errors raise `TypeError`. No custom exception hierarchy
  (see "Errors" below).
- Rust `&[u8]` / `Vec<u8>` become buffer-protocol arguments (`bytes`,
  `bytearray`, `memoryview`, NumPy `uint8` arrays, `array.array`), plus `str`
  (validated ASCII). Echo: results derived from a user-supplied sequence
  argument return the same type as the argument (`str` in → `str` out;
  anything else in → `bytes` out). No lifetimes at the boundary —
  everything is owned.

### Errors

- Raise built-in exceptions (`ValueError`, `TypeError`). A custom exception
  hierarchy was considered but rejected: with abi3, pyo3 does not support
  subclassing native exception types. Users can catch `ValueError` for all
  invalid-input conditions.
- Rust panics (empty/over-long patterns, empty text, no matches) are
  validated up front and converted to exceptions.

### Scoring functions

- Scoring functions are **constrained**, not arbitrary callables. Arbitrary
  Python callables would add a Python-callback to every DP cell, be hard to
  document, and bypass the built-in scoring tables.
- Named scorers are provided (e.g. `match_mismatch(match=2, mismatch=-1)`,
  BLOSUM/PAM tables from rust-bio's `scores` module).
- An opt-in callable escape hatch may be added later, documented as such.
- `Ukkonen` is restricted to unit cost (the Rust default); `allow_swaps` and
  `allow_indels` are exposed as boolean flags.

### NumPy interop

- All sequence arguments accept buffer-protocol objects, so NumPy arrays
  work without conversion.
- Results are returned as plain Python lists/ints/tuples, not NumPy arrays
  (predictable, dependency-free). Alignment/stats modules may return NumPy
  arrays where that is genuinely more natural — decide per module.

### Naming

- Python classes are `CamelCase` (matching Rust names, e.g. `Myers`,
  `ShiftAnd`); methods are `snake_case` (matching Rust method names).
- Module-level functions, when added, are `snake_case`.

## Current state (v0.1.0)

Done and committed (`2eac3b5`):

- Scaffolding: maturin mixed layout, abi3-py311, `roquefort._roquefort`
  native module, `roquefort` pure-Python package.
- **Pattern matching** wrapped and tested:
  - `KMP`, `Horspool`, `ShiftAnd`, `BOM`, `BNDM` — exact matching,
    `find_all(text) -> list[int]`
  - `Ukkonen` — approximate matching, `find_all_end(pattern, text, k) -> list[(end, distance)]`
  - `Myers` — approximate matching, `distance`, `find_all_end`,
    `find_best_end`, `find_all` (with `(start, end, distance)` tuples)
  - `MyersBuilder` — `ambig()`, `text_wildcard()`, `build()`
- Test suite (`tests/test_pattern_matching.py`): 40 tests, mirroring the
  Rust tests in `src/pattern_matching/*`, plus NumPy-input and error-path
  cases.
- `README.md`, `PLAN.md`, git repo with one initial commit.

Done in phase 2 (alignment), uncommitted:

- **Pairwise alignment**: `Scoring` (constrained; match/mismatch/gap-open/
  gap-extend + optional clip penalties, validated up front) and `Aligner`
  with `global_()` / `semiglobal()` / `local()` / `custom()`. `Alignment`
  results expose `.score`, `.x`, `.y` (aligned strings with `-` gaps,
  implicit clipping included), `.operations` (list of `(tag, length)` tuples),
  `.path()`, `.cigar(hard_clip=False)` (raises `ValueError` for global/local),
  `.pretty(ncol)`, start/end positions, `.x_aln_len`/`.y_aln_len`, `.mode`,
  and equality/hash.
- **Banded alignment**: `BandedAligner` (k-mer band, same API).
- **Partial-order alignment**: `POAAligner` (chainable: `.global_(q).add_to_graph()`),
  `PoaAlignment` (`.score`, `.operations`), `.consensus()`, `.graph_dot()`,
  `.pretty(ncol)`.
- **Sparse k-mer DP**: `find_kmer_matches`, `hash_kmers`, `lcskpp`, `sdpkpp`,
  `sdpkpp_union_lcskpp_path`, `expand_kmer_matches`, `SparseAlignmentResult`
  (`.path`, `.score`, `.dp_vector`).
- **Distances**: `hamming`, `simd_hamming`, `levenshtein`, `simd_levenshtein`,
  `bounded_levenshtein` (returns `None` when the distance exceeds `k`).
- Test suite (`tests/test_alignment.py`): 95 tests, mirroring the Rust tests
  in `src/alignment/pairwise/mod.rs`, `banded.rs`, `poa.rs`, `sparse.rs` and
  `distance.rs`, plus NumPy-input and error-path cases.

Not done yet: everything else (see roadmap). Phase 7 (str/bytes echo) is
implemented — see roadmap.

## Roadmap

### Phase 2 — Alignment ✅

Rust: `alignment/pairwise`, `alignment/banded`, `alignment/sparse`,
`alignment/poa`, `alignment/distance`.

Implemented API (deviations from the original sketch noted):

```python
from roquefort import Aligner, Scoring

scoring = Scoring.match_mismatch(match_score=1, mismatch_score=-1, gap_open=-5, gap_extend=-1)
aligner = Aligner(scoring)
result = aligner.global_(x, y)                    # or semiglobal/local/custom
result.score                                      # int
result.x, result.y                                # aligned strings (bytes)
result.operations                                 # [(tag, length), ...]
```

Deviations from the sketch:

- `Aligner` class with methods instead of a single `pairwise_align` function
  (mirrors the Rust `Aligner` type; reusable across alignments).
- `Alignment` is a pyo3 class (with `.score`, `.x`, `.y`, `.operations`,
  `.path()`, `.cigar()`, `.pretty()`, start/end positions, `.x_aln_len`/`.y_aln_len`)
  rather than a Python dataclass. pyo3 classes give us `__eq__`/`__hash__`
  for free and keep the ABI simple.
- Clip penalties are exposed as explicit `xclip_prefix`/`xclip_suffix`/
  `yclip_prefix`/`yclip_suffix` keyword arguments on `Scoring` (the Rust
  `xclip()`/`yclip()` builder shortcuts are not exposed; use the explicit
  arguments instead).
- POA: `POAAligner` (chainable) wrapping the Rust partial-order aligner,
  with `PoaAlignment` results.
- Sparse k-mer DP and distance functions are exposed as module-level
  functions.

Mirror Rust tests in `alignment/pairwise/mod.rs`, `banded.rs`, `poa.rs`,
`distance.rs`, `sparse.rs` — done (95 tests).

### Phase 3 — Data structures ✅

Rust: `suffix_array`, `bwt`, `wavelet_matrix`, `fmindex`, `rank_select`,
`bit_tree`, `bitenc`, `interpolation_table`, `interval_tree` (AVL + array-backed),
`qgram_index`, `annot_map`, `smallints`.

- Expose constructors + methods; own the data (no borrowed views).
- Mirror Rust tests in each module + `tests/data_structures/`.

Implemented API (deviations from the original sketch noted):

- `SuffixArray` is a class (mirrors the Rust `SuffixArray` type);
  `lcp(text, sa)` is a module-level function; `SampledSuffixArray` wraps the
  Rust `SampledSuffixArray`. `suffix_array(text)` and `sampled_suffix_array(text)`
  are module-level convenience functions.
- `bwt(text, sa)`, `invert_bwt(bwt)`, `less(bwt, alphabet)`, `bwtfind(bwt, alphabet)`
  are module-level functions; `Occ` and `FMIndex`/`FMDIndex` are classes.
- `WaveletMatrix` mirrors the Rust `WaveletMatrix` with `rank` and `width`
  (the Rust type has no `get`/`select`/`reverse`/`len` to expose; the text
  itself is not retained).
- `RankSelect` is a class (Rust `RankSelect`) with `rank_1`/`rank_0`/`select_1`/
  `select_0`/`get`, plus `push`/`extend`/`rank`/`select` for building sequences.
- `BitEnc` mirrors the Rust `BitEnc` (`push`/`push_values`/`set`/`iter`/`get`,
  `nr_blocks`/`nr_symbols`, `clear`); values are validated against the width.
- `InterpolationTable` is a class built over a user-supplied function.
- `IntervalTree` (AVL) and `ArrayBackedIntervalTree` are classes; `IntervalEntry`
  exposes `interval()`/`start()`/`end()`/`data()`. The array-backed tree requires
  an explicit `index()` call (raises `ValueError` before indexing).
- `QGramIndex` is a class; `matches`/`exact_matches` return `Match`/`ExactMatch`
  objects whose `pattern()`/`text()` are `Interval` objects.
- `AnnotMap` is a class with `insert(refid, start, end, data)` / `find(refid, start, end)`
  (end-exclusive) returning `AnnotationEntry` objects.
- `SmallInts` is a class with `push`/`set`/`get`/`iter`/`decompress`, plus
  `SmallInts.from_elem` and `SmallInts.with_capacity`.
- `Alphabet` wraps the Rust `Alphabet` with `insert`, `is_word`, `len`,
  `is_empty`, `max_symbol`, `intersection`/`difference`/`union`, `__eq__`.

Mirror Rust tests in each module + `tests/data_structures/` — done.

### Phase 4 — IO ✅

Rust: `io/fasta`, `io/fastq`, `io/fastx`, `io/gff`, `io/bed`, `io/bedpe`, `io/newick`.

- Readers as Python classes with `.records()` (eager lists in v1).
- Writers as context-managed or explicitly-closed objects.
- Mirror Rust tests; use the `tests/data_structures` fixtures where they
  apply.

Implemented API (deviations from the original sketch noted):

- Readers accept a path (`str` or `os.PathLike`) or a buffer-protocol
  object (`bytes`, `bytearray`, `memoryview`, NumPy arrays, ...) with the
  content. Writers are path-only.
- Records are classes with getters/setters and `__eq__`/`__hash__`/`__repr__`/
  `__str__` (FASTA/FASTQ/FASTX). GFF attributes are returned as a dict mapping
  key -> list of values (multi-value keys preserved).
- Writers: `write(record)`, `flush()` (FASTA/FASTQ only — the underlying
  `common::Writer` has no flush for BED/BEDPE/GFF; `close()` drops the inner
  writer which flushes on drop), `close()`, context manager.
- `FastxWriter` is a Python-level helper (rust-bio has no FASTX writer):
  delegates to `FastaWriter`/`FastqWriter`, switches by record kind, raises
  `ValueError` if a file mixes kinds.
- `NewickTree` is read-only; `nodes()`/`edges()` return lists of node names
  (edges are `(parent, child, length)` tuples), `taxa()` returns leaf nodes,
  `root()` returns the unique node with no incoming edge.

Mirror Rust tests in `io/fasta.rs`, `io/fastq.rs`, `io/fastx.rs`, `io/gff.rs`,
`io/bed.rs`, `io/bedpe.rs`, `io/newick.rs` (newick has no unit tests in
rust-bio; covered via doc examples) — done (95 tests).

### Phase 5 — Stats & seq analysis ✅

Rust: `stats/hmm`, `stats/pairhmm`, `stats/bayesian`, `stats/probs`,
`stats/combinatorics`, `seq_analysis/*`, `scores/*`, `alphabets/*`, `pssm/*`,
`utils/*`.

- HMM: `Model` classes + `viterbi`/`baum_welch` functions.
- `alphabets`: DNA/RNA/protein alphabets with `Ambiguous`-style handling.
- `scores`: PAM/BLOSUM tables as named constants (e.g. `scores.blosum62`).
- `pssm`: `DNAMotif`/`ProtMotif` matching.
- `seq_analysis`: GC content, ORF, melting temperature.

Implemented API (deviations from the original sketch noted):

- **HMM** (`HMM`): wraps `bio::stats::hmm::discrete_emission::Model` (not the
  trainable `discrete_emission_opt_end` variant, which prints to stdout on
  `train_baum_welch`). Constructor takes linear transition/observation/initial
  probabilities as nested lists or NumPy arrays (validated rectangular and
  consistent). `viterbi(observations)` returns `(path, log_prob)`;
  `forward(observations)`/`backward(observations)` return
  `(prob_table, log_prob)`; `baum_welch(observations)` returns
  `(pi, transitions, observations_hat, end)` with linear probabilities.
  `num_states`/`num_observations` getters. Gaussian emissions are excluded
  (the wrapper would need a Python-side `Normal` type).
- **Combinatorics**: `combinations(n, k)`, `combinations_with_repl(n, k)`,
  `scaled_combinations(n, k, scale)` — module-level functions.
- **Bayesian**: `expected_fdr(peps)` (linear probabilities in [0, 1], returns
  linear probabilities), `BayesFactor` class (`value` getter,
  `evidence_kass_raftery()` returning the string form).
- **seq_analysis**: `gc_content`/`gc3_content` (module-level), `tm_nn(sequence,
  c_sequence=None, params=None)` (returns `f64`), `OrfFinder`/`Orf` classes
  (`find_all(sequence)` returns a list of `Orf` objects with `start`/`end`/
  `offset`/`length()`/`sequence(seq)`). `TmNnParams` is a class with
  keyword-only args mirroring the Rust fields (defaults: DNA_NN3, DNA_DE1,
  Na=50 mM, dnac1=dnac2=25 nM, saltcorr=5, strict, shift=0); `nn_table`/
  `de_table` are accepted as strings (e.g. `"dna_nn3"`). `NnTable`/`DeTable`
  classes are exposed standalone for parsing.
- **Scores**: module-level `blosum30`/`blosum45`/`blosum62`/`pam40`/`pam120`/
  `pam200`/`pam250` functions taking single-character symbols (`bytes` or
  `str`). Lowercase symbols are rejected (rust-bio panics on them).
- **PSSM**: `DNAMotif`/`ProtMotif` classes with `from_seqs(seqs, pseudos=None)`
  staticmethod (pseudos length = monomer count: 4 for DNA, 20 for protein),
  `len()`, `scores()`, `min_score`/`max_score`, `info_content()`,
  `degenerate_consensus()`, `score(seq)` -> `ScoredPos` (`loc`/`sum`/`scores`).
- **Alphabets**: `dna_alphabet()`/`dna_n_alphabet()`/`dna_iupac_alphabet()`/
  `rna_alphabet()`/`rna_n_alphabet()`/`rna_iupac_alphabet()`/
  `protein_alphabet()`/`protein_iupac_alphabet()` (all return `Alphabet`
  instances), plus `dna_complement`/`dna_revcomp`/`dna_iupac_mask`/
  `rna_complement`/`rna_revcomp`.

Exclusions (documented): `stats/pairhmm` (trait-based: `EmissionParameters`/
`GapParameters`/`StartEndGapParameters` — needs Rust-side trait impls),
`stats/probs` (`Prob`/`LogProb` newtypes not in the PLAN bullets), `utils/*`
(`scan`/`prescan`/`trim_newline` not in the PLAN bullets), `utils/text.rs`
(not in PLAN bullets).

Mirror Rust tests in `stats/hmm/mod.rs`, `stats/combinatorics.rs`,
`stats/bayesian/mod.rs`, `stats/bayesian/bayes_factors.rs`,
`seq_analysis/gc.rs`, `seq_analysis/orf.rs`,
`seq_analysis/melting_temp.rs`, `scores/{blosum30,blosum45,blosum62,pam40,pam120,pam200,pam250}.rs`,
`alphabets/{dna,rna,protein}.rs`, `pattern_matching/pssm/{dnamotif,protmotif}.rs`
— done (78 tests).

### Phase 6 — Polish ✅

- Type stubs — hand-written `.pyi` (`python/roquefort/_roquefort.pyi` and
  `__init__.pyi`, both checked with `mypy --strict`) plus a `py.typed` marker
  (PEP 561). pyo3's `--generate-stubs` (experimental-inspect) was not used:
  it is experimental/incomplete and only works with inline Rust modules, not
  the function-based `#[pymodule] fn _roquefort(...)` used here.
- NumPy-native return types — `expected_fdr` returns a 1-D `float64` array;
  `HMM.forward`/`backward` return `([time × state] float64 array, log-prob)`;
  `HMM.baum_welch` returns `(pi, transitions, observations, ends)` as NumPy
  arrays (linear scale). Arrays are built at runtime via `py.import("numpy")`
  (numpy>=1.24 is a hard dependency); no new crates. Alignment matrices are
  intentionally not returned: rust-bio keeps the DP matrix private (internal
  `Vec<TracebackCell>`), so there is nothing to expose.
- Packaging — `CHANGELOG.md` (0.1.0 entry), `LICENSE` (MIT), release workflow
  (`.github/workflows/release.yml`: tag-push → abi3 wheel build → PyPI publish,
  with a tag/version check), CI workflow (`.github/workflows/ci.yml`: pytest
  across Python 3.11–3.14 on Linux/macOS/Windows + mypy on the stubs), README
  updated (type stubs, NumPy returns, testing, releases sections).
- Fuzz/benchmark parity — deliberately not re-implemented at the Python level:
  benchmarks and fuzzing live in the upstream rust-bio repository. Python
  tests cover behavior, not performance.

### Phase 7 — str/bytes echo ✅

Goal: accept `str` as a sequence argument anywhere buffer-protocol objects are
currently accepted, and echo the argument type in results derived from it:

```python
dna_revcomp("A") == "T"      # str in → str out
dna_revcomp(b"A") == b"T"    # bytes in → bytes out
```

Design:

- New `src/seq.rs`: `Echo` enum (`Str` / `Bytes`) and `Seq { bytes: Vec<u8>,
  echo: Echo }`.
  - Extraction helper: `PyString` → validate `is_ascii()` up front (else
    `ValueError`) → `Echo::Str`; anything else → existing buffer-protocol path
    → `Echo::Bytes`. `str` must be checked before the buffer fallback: `str`
    supports the buffer protocol. ASCII validation guarantees output is always
    valid UTF-8, so echoing cannot fail (no `unwrap()` at the boundary).
  - Output helper: `Echo::Str` → `PyString`; `Echo::Bytes` → `PyBytes`.
- Echo rule: results derived from a user-supplied sequence argument return
  `str` (if the argument was `str`) or `bytes` (otherwise; non-str buffer
  inputs — `memoryview`, NumPy arrays, `bytearray` — echo as `bytes`).
- Objects that store sequences derived from arguments keep the echo kind
  alongside the bytes, echoed per argument (`x=str, y=bytes` → `.x` is `str`,
  `.y` is `bytes`): `Alignment.x`/`.y`, `DNAMotif`/`ProtMotif`
  `degenerate_consensus()`, record getters (`FastaRecord.seq`,
  `FastqRecord.seq`/`.qual`, `FastxRecord.seq`).
  Echo kind is metadata: it is not stored in, nor compared by, `__eq__`/
  `__hash__`.
- Mixed-type arguments are supported (`x=str, y=bytes`); each output echoes
  its own argument.
- `POAAligner.consensus()` is derived from a graph built from the reference
  plus every query added, so per-argument echo is ill-defined: it returns
  `bytes`.
- IO records: constructor and setters echo (argument supplied → echo);
  records parsed from files return `bytes` (no provenance to echo). Readers,
  writers and the file-path argument are unaffected.
- Explicitly out of scope: file-derived record contents; non-sequence returns
  (lists/ints/tuples); NumPy-as-sequence-input echo (always `bytes`).

Stubs: `.pyi` overloads (`str` in → `str` out; `bytes`/buffer in → `bytes` out).

Tests: echo cases for every echoing function/method (str in → str out,
bytes in → bytes out, memoryview/NumPy in → bytes out), ASCII-validation
`ValueError`, file-derived records return `bytes`.

## Test strategy

- **Mirror Rust tests**: each Rust `#[test]` in a wrapped module has a
  corresponding Python test in `tests/`, with the same name and assertions
  where possible. This is the primary correctness signal.
- **Parity check**: a small script (or a CI step) that lists Rust test names
  vs. Python test names per module, so drift is caught early.
- **Doctests**: where Rust doctests are good examples, surface them as
  Python docstring examples.
- **Error paths**: explicitly test that Rust panics are converted to
  exceptions (empty patterns, over-long patterns, empty text, no matches).
- **NumPy inputs**: every sequence argument is tested with a NumPy array,
  not just `bytes`.

## Tooling & CI

- Build: `maturin develop` (local), `maturin build` (wheels).
- Test: `pytest`.
- CI (GitHub Actions): build wheels + run pytest across Python 3.11–3.14 on
  Linux/macOS/Windows.
- Pre-commit (optional): rustfmt + clippy + pytest.

## Open questions

1. Should the Python API expose the `long::Myers` (unlimited-length patterns)
   variant? (Currently only `u64`, max 64 symbols.)
2. Should iterators be lazily returned (iterator protocol) or eager lists?
   Current: eager lists.
3. Should `Scoring` accept a callable as an explicit escape hatch?
4. Should IO readers return generators or lists?
5. Should stats functions return NumPy arrays or lists?
6. Package name on PyPI: `roquefort` is a placeholder — confirm.

## Known limitations / trade-offs

- **abi3 + no custom exceptions**: built-in exceptions only.
- **No custom exception hierarchy**: see above.
- **Myers is u64-only**: patterns up to 64 symbols (not `long::Myers`).
- **Eager lists**: no lazy iterators yet.
- **No type stubs yet**.
- **No alignment/IO/stats yet**.
