# roquefort

A Pythonic wrapper for the [rust-bio](https://github.com/rust-bio/rust-bio) bioinformatics library.

`roquefort` exposes rust-bio's algorithms and data structures through a
Pythonic API built with [PyO3](https://pyo3.rs/) and [maturin](https://www.maturin.rs/).

## Status

Early development. Currently wrapped:

- **Pattern matching**: KMP, Horspool, ShiftAnd, BOM, BNDM, Ukkonen, Myers
  (plus `MyersBuilder` for ambiguity/wildcard support)

Planned: alignment, data structures, IO, statistics.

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

Invalid input (empty or over-long patterns, empty text, no matches) raises
`ValueError` instead of panicking. Note that with abi3, pyo3 does not support
subclassing native exceptions, so built-in exceptions are used throughout.

## Testing

```bash
python -m pytest
```

## License

MIT
