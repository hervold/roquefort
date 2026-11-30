// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrappers for the rust-bio pattern matching algorithms.
//!
//! All sequence arguments accept any buffer-protocol object (`bytes`,
//! `bytearray`, `memoryview`, NumPy arrays of `uint8`, `array.array`, ...).

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::errors::err;

/// Copy a buffer into an owned `Vec<u8>`.
///
/// The buffer must be C-contiguous and of element size 1 (the extraction
/// itself validates the element size and format).
pub(crate) fn buffer_to_vec<'py>(py: Python<'py>, buf: &PyBuffer<u8>) -> PyResult<Vec<u8>> {
    let slice = buf
        .as_slice(py)
        .ok_or_else(|| PyErr::new::<PyTypeError, _>("buffer must be C-contiguous"))?;
    let mut out = Vec::with_capacity(slice.len());
    for cell in slice {
        out.push(cell.get());
    }
    Ok(out)
}

/// Check that a pattern is non-empty.
fn check_pattern(pattern: &[u8]) -> PyResult<()> {
    if pattern.is_empty() {
        return err("pattern cannot be empty");
    }
    Ok(())
}

/// Check that a pattern does not exceed the `u64` bit-vector limit (64 symbols).
fn check_pattern_len(pattern: &[u8]) -> PyResult<()> {
    check_pattern(pattern)?;
    if pattern.len() > 64 {
        return err(format!(
            "pattern too long ({} symbols, max 64)",
            pattern.len()
        ));
    }
    Ok(())
}

/// Knuth-Morris-Pratt algorithm.
///
/// Builds an automaton from the pattern once, then scans text in O(n).
#[pyclass(name = "KMP", module = "roquefort")]
pub struct KMP {
    pattern: Vec<u8>,
}

#[pymethods]
impl KMP {
    /// Create a new KMP instance for the given pattern.
    #[new]
    fn new(py: Python<'_>, pattern: PyBuffer<u8>) -> PyResult<Self> {
        let pattern = buffer_to_vec(py, &pattern)?;
        check_pattern(&pattern)?;
        Ok(KMP { pattern })
    }

    /// Find all matches of the pattern in `text`.
    ///
    /// Returns a list of start positions.
    fn find_all(&self, py: Python<'_>, text: PyBuffer<u8>) -> PyResult<Vec<usize>> {
        let text = buffer_to_vec(py, &text)?;
        let kmp = bio::pattern_matching::kmp::KMP::new(self.pattern.as_slice());
        Ok(kmp.find_all(text.as_slice()).collect())
    }
}

/// Horspool algorithm.
///
/// Window-based, similar to but faster than Boyer-Moore for large alphabets.
#[pyclass(name = "Horspool", module = "roquefort")]
pub struct Horspool {
    pattern: Vec<u8>,
}

#[pymethods]
impl Horspool {
    /// Create a new Horspool instance for the given pattern.
    #[new]
    fn new(py: Python<'_>, pattern: PyBuffer<u8>) -> PyResult<Self> {
        let pattern = buffer_to_vec(py, &pattern)?;
        check_pattern(&pattern)?;
        Ok(Horspool { pattern })
    }

    /// Find all matches of the pattern in `text`.
    ///
    /// Returns a list of start positions.
    fn find_all(&self, py: Python<'_>, text: PyBuffer<u8>) -> PyResult<Vec<usize>> {
        let text = buffer_to_vec(py, &text)?;
        let horspool = bio::pattern_matching::horspool::Horspool::new(self.pattern.as_slice());
        Ok(horspool.find_all(text.as_slice()).collect())
    }
}

/// Shift-and algorithm.
///
/// Fast for patterns of less than 64 symbols and small alphabets.
#[pyclass(name = "ShiftAnd", module = "roquefort")]
pub struct ShiftAnd {
    inner: bio::pattern_matching::shift_and::ShiftAnd,
}

#[pymethods]
impl ShiftAnd {
    /// Create a new ShiftAnd instance for the given pattern.
    ///
    /// Patterns must contain less than 64 symbols.
    #[new]
    fn new(py: Python<'_>, pattern: PyBuffer<u8>) -> PyResult<Self> {
        let pattern = buffer_to_vec(py, &pattern)?;
        check_pattern(&pattern)?;
        if pattern.len() >= 64 {
            return err(format!(
                "pattern too long ({} symbols, max 63)",
                pattern.len()
            ));
        }
        Ok(ShiftAnd {
            inner: bio::pattern_matching::shift_and::ShiftAnd::new(pattern.as_slice()),
        })
    }

    /// Find all matches of the pattern in `text`.
    ///
    /// Returns a list of start positions.
    fn find_all(&self, py: Python<'_>, text: PyBuffer<u8>) -> PyResult<Vec<usize>> {
        let text = buffer_to_vec(py, &text)?;
        Ok(self.inner.find_all(text.as_slice()).collect())
    }
}

/// Backward oracle matching (BOM) algorithm.
///
/// Best case O(n / m) for long patterns.
#[pyclass(name = "BOM", module = "roquefort")]
pub struct BOM {
    inner: bio::pattern_matching::bom::BOM,
}

#[pymethods]
impl BOM {
    /// Create a new BOM instance for the given pattern.
    #[new]
    fn new(py: Python<'_>, pattern: PyBuffer<u8>) -> PyResult<Self> {
        let pattern = buffer_to_vec(py, &pattern)?;
        check_pattern(&pattern)?;
        Ok(BOM {
            inner: bio::pattern_matching::bom::BOM::new(pattern.as_slice()),
        })
    }

    /// Find all matches of the pattern in `text`.
    ///
    /// Returns a list of start positions.
    fn find_all(&self, py: Python<'_>, text: PyBuffer<u8>) -> PyResult<Vec<usize>> {
        let text = buffer_to_vec(py, &text)?;
        Ok(self.inner.find_all(text.as_slice()).collect())
    }
}

/// Backward nondeterministic DAWG matching (BNDM) algorithm.
///
/// Fast for patterns of less than 64 symbols.
#[pyclass(name = "BNDM", module = "roquefort")]
pub struct BNDM {
    inner: bio::pattern_matching::bndm::BNDM,
}

#[pymethods]
impl BNDM {
    /// Create a new BNDM instance for the given pattern.
    ///
    /// Patterns must contain less than 64 symbols.
    #[new]
    fn new(py: Python<'_>, pattern: PyBuffer<u8>) -> PyResult<Self> {
        let pattern = buffer_to_vec(py, &pattern)?;
        check_pattern(&pattern)?;
        if pattern.len() >= 64 {
            return err(format!(
                "pattern too long ({} symbols, max 63)",
                pattern.len()
            ));
        }
        Ok(BNDM {
            inner: bio::pattern_matching::bndm::BNDM::new(pattern.as_slice()),
        })
    }

    /// Find all matches of the pattern in `text`.
    ///
    /// Returns a list of start positions.
    fn find_all(&self, py: Python<'_>, text: PyBuffer<u8>) -> PyResult<Vec<usize>> {
        let text = buffer_to_vec(py, &text)?;
        Ok(self.inner.find_all(text.as_slice()).collect())
    }
}

/// Bounded Ukkonen algorithm for approximate pattern matching.
///
/// Finds all matches of a pattern in a text with up to `k` errors.
/// Uses unit costs (1 per substitution/indel); custom cost functions are
/// not exposed yet.
#[pyclass(name = "Ukkonen", module = "roquefort")]
pub struct Ukkonen {
    inner: bio::pattern_matching::ukkonen::Ukkonen<fn(u8, u8) -> u32>,
}

#[pymethods]
impl Ukkonen {
    /// Create a new Ukkonen instance.
    ///
    /// `allow_swaps`: allow adjacent swaps (e.g. CG -> GC) at unit cost.
    /// `allow_indels`: allow insertions and deletions at unit cost.
    #[new]
    fn new(allow_swaps: bool, allow_indels: bool) -> Self {
        let mut inner = bio::pattern_matching::ukkonen::Ukkonen::with_capacity(
            16,
            bio::pattern_matching::ukkonen::unit_cost as fn(u8, u8) -> u32,
        );
        inner.allow_swaps(allow_swaps);
        inner.allow_indels(allow_indels);
        Ukkonen { inner }
    }

    /// Find all matches of `pattern` in `text` with up to `k` errors.
    ///
    /// Returns a list of `(end, distance)` tuples, where `end` is the
    /// (0-based) position of the last matching symbol and `distance` is the
    /// edit distance.
    fn find_all_end(
        &mut self,
        py: Python<'_>,
        pattern: PyBuffer<u8>,
        text: PyBuffer<u8>,
        k: usize,
    ) -> PyResult<Vec<(usize, usize)>> {
        let pattern = buffer_to_vec(py, &pattern)?;
        let text = buffer_to_vec(py, &text)?;
        check_pattern(&pattern)?;
        let matches = self
            .inner
            .find_all_end(pattern.as_slice(), text.as_slice(), k);
        Ok(matches.collect())
    }
}

/// Myers bit-parallel approximate pattern matching algorithm.
///
/// Finds all matches up to a given edit distance k. Patterns must contain
/// at most 64 symbols.
#[pyclass(name = "Myers", module = "roquefort")]
pub struct Myers {
    inner: bio::pattern_matching::myers::Myers<u64>,
}

#[pymethods]
impl Myers {
    /// Create a new Myers instance for the given pattern.
    ///
    /// Patterns must contain at most 64 symbols.
    #[new]
    fn new(py: Python<'_>, pattern: PyBuffer<u8>) -> PyResult<Self> {
        let pattern = buffer_to_vec(py, &pattern)?;
        check_pattern_len(&pattern)?;
        Ok(Myers {
            inner: bio::pattern_matching::myers::Myers::new(pattern.as_slice()),
        })
    }

    /// Calculate the edit distance of the pattern to the given text.
    fn distance(&self, py: Python<'_>, text: PyBuffer<u8>) -> PyResult<u8> {
        let text = buffer_to_vec(py, &text)?;
        if text.is_empty() {
            return err("text cannot be empty");
        }
        Ok(self.inner.distance(text.as_slice()))
    }

    /// Find all matches of the pattern in `text` with edit distance up to `max_dist`.
    ///
    /// Returns a list of `(end, distance)` tuples, where `end` is the
    /// (0-based) position of the last matching symbol.
    fn find_all_end(
        &self,
        py: Python<'_>,
        text: PyBuffer<u8>,
        max_dist: u8,
    ) -> PyResult<Vec<(usize, u8)>> {
        let text = buffer_to_vec(py, &text)?;
        Ok(self.inner.find_all_end(text.as_slice(), max_dist).collect())
    }

    /// Find the best match of the pattern in `text`.
    ///
    /// Returns a `(end, distance)` tuple. Raises `ValueError` if no match is
    /// found.
    fn find_best_end(&self, py: Python<'_>, text: PyBuffer<u8>) -> PyResult<(usize, u8)> {
        let text = buffer_to_vec(py, &text)?;
        let mut best: Option<(usize, u8)> = None;
        for (end, dist) in self.inner.find_all_end(text.as_slice(), u8::MAX) {
            if best.map_or(true, |(_, d)| dist < d) {
                best = Some((end, dist));
            }
        }
        best.ok_or_else(|| PyErr::new::<PyValueError, _>("no matches found"))
    }

    /// Find all matches of the pattern in `text` with edit distance up to `max_dist`.
    ///
    /// Returns a list of `(start, end, distance)` tuples, where `start` and
    /// `end` are the 0-based positions of the first and last matching symbol
    /// (`end` is exclusive).
    fn find_all(
        &mut self,
        py: Python<'_>,
        text: PyBuffer<u8>,
        max_dist: u8,
    ) -> PyResult<Vec<(usize, usize, u8)>> {
        let text = buffer_to_vec(py, &text)?;
        Ok(self.inner.find_all(text.as_slice(), max_dist).collect())
    }
}

/// Builds a Myers instance, allowing to specify ambiguities and wildcards.
#[pyclass(name = "MyersBuilder", module = "roquefort")]
pub struct MyersBuilder {
    inner: bio::pattern_matching::myers::MyersBuilder,
}

#[pymethods]
impl MyersBuilder {
    #[new]
    fn new() -> Self {
        MyersBuilder {
            inner: Default::default(),
        }
    }

    /// Allow `byte` (e.g. `b'N'`) to match all `equivalents` in the text,
    /// as well as itself. Can be called multiple times with the same symbol.
    fn ambig(&mut self, py: Python<'_>, byte: u8, equivalents: PyBuffer<u8>) -> PyResult<()> {
        let equivalents = buffer_to_vec(py, &equivalents)?;
        self.inner.ambig(byte, equivalents.iter());
        Ok(())
    }

    /// Allow `wildcard` in the text to be matched by any symbol of the pattern.
    fn text_wildcard(&mut self, wildcard: u8) -> PyResult<()> {
        self.inner.text_wildcard(wildcard);
        Ok(())
    }

    /// Build a Myers instance (bit vector type u64, patterns up to 64 symbols).
    fn build(&self, py: Python<'_>, pattern: PyBuffer<u8>) -> PyResult<Myers> {
        let pattern = buffer_to_vec(py, &pattern)?;
        check_pattern_len(&pattern)?;
        Ok(Myers {
            inner: self.inner.build_64(pattern.as_slice()),
        })
    }
}
