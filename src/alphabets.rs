// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Minimal Pythonic wrapper for the rust-bio `Alphabet` type.
//!
//! This is a dependency of the data structure wrappers (BWT, FM-index,
//! q-gram index). The full alphabet API (DNA/RNA/protein alphabets with
//! ambiguous-symbol handling) lands in phase 5.

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;

use crate::pattern_matching::buffer_to_vec;

/// A set of symbols (an alphabet), mirroring rust-bio's `Alphabet`.
///
/// Symbols are byte values; a text is a word over the alphabet if every
/// symbol occurs in the alphabet.
#[pyclass(name = "Alphabet", module = "roquefort")]
pub struct Alphabet {
    inner: bio::alphabets::Alphabet,
}

impl Alphabet {
    /// Access the inner Rust alphabet (used by the data structure wrappers).
    pub(crate) fn inner(&self) -> &bio::alphabets::Alphabet {
        &self.inner
    }

    /// Is the alphabet empty?
    pub(crate) fn is_empty_inner(&self) -> bool {
        self.inner.is_empty()
    }
}

#[pymethods]
impl Alphabet {
    /// Create a new alphabet from the given symbols.
    #[new]
    fn new(py: Python<'_>, symbols: PyBuffer<u8>) -> PyResult<Self> {
        let symbols = buffer_to_vec(py, &symbols)?;
        Ok(Alphabet {
            inner: bio::alphabets::Alphabet::new(symbols),
        })
    }

    /// Insert a symbol into the alphabet.
    fn insert(&mut self, a: u8) {
        self.inner.insert(a);
    }

    /// Check whether `text` is a word over this alphabet.
    fn is_word(&self, py: Python<'_>, text: PyBuffer<u8>) -> PyResult<bool> {
        let text = buffer_to_vec(py, &text)?;
        Ok(self.inner.is_word(text))
    }

    /// Number of symbols in the alphabet.
    fn len(&self) -> usize {
        self.inner.len()
    }

    /// Is the alphabet empty?
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// The lexicographically maximal symbol, or `None` if the alphabet is empty.
    fn max_symbol(&self) -> Option<u8> {
        self.inner.max_symbol()
    }

    /// Return a new alphabet taking the intersection between this and `other`.
    fn intersection(&self, other: &Alphabet) -> Alphabet {
        Alphabet {
            inner: self.inner.intersection(&other.inner),
        }
    }

    /// Return a new alphabet taking the difference between this and `other`.
    fn difference(&self, other: &Alphabet) -> Alphabet {
        Alphabet {
            inner: self.inner.difference(&other.inner),
        }
    }

    /// Return a new alphabet taking the union between this and `other`.
    fn union(&self, other: &Alphabet) -> Alphabet {
        Alphabet {
            inner: self.inner.union(&other.inner),
        }
    }

    fn __eq__(&self, other: &Alphabet) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        let mut symbols: Vec<u8> = self.inner.symbols.iter().map(|s| s as u8).collect();
        symbols.sort_unstable();
        format!("Alphabet({:?})", symbols)
    }
}
