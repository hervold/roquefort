// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrappers for the rust-bio BWT algorithms.

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;

use crate::errors::err;
use crate::pattern_matching::buffer_to_vec;

/// Calculate the Burrows-Wheeler transform of `text` given its suffix array `pos`.
#[pyfunction]
pub fn bwt(py: Python<'_>, text: PyBuffer<u8>, pos: Vec<usize>) -> PyResult<Vec<u8>> {
    let text = buffer_to_vec(py, &text)?;
    if text.is_empty() {
        return err("text cannot be empty");
    }
    if text.len() != pos.len() {
        return err(format!(
            "text length ({}) does not match suffix array length ({})",
            text.len(),
            pos.len()
        ));
    }
    Ok(bio::data_structures::bwt::bwt(&text, pos.as_slice()))
}

/// Invert a BWT back into the original text.
///
/// Only works if the last sentinel in the original text is unique and
/// lexicographically the smallest.
#[pyfunction]
pub fn invert_bwt(py: Python<'_>, bwt: PyBuffer<u8>) -> PyResult<Vec<u8>> {
    let bwt = buffer_to_vec(py, &bwt)?;
    if bwt.is_empty() {
        return err("bwt cannot be empty");
    }
    Ok(bio::data_structures::bwt::invert_bwt(&bwt))
}

/// Calculate the less array for a given BWT.
#[pyfunction]
pub fn less(py: Python<'_>, bwt: PyBuffer<u8>, alphabet: &crate::alphabets::Alphabet) -> PyResult<Vec<usize>> {
    let bwt = buffer_to_vec(py, &bwt)?;
    if bwt.is_empty() {
        return err("bwt cannot be empty");
    }
    if alphabet.is_empty_inner() {
        return err("alphabet cannot be empty");
    }
    Ok(bio::data_structures::bwt::less(&bwt, alphabet.inner()))
}

/// Calculate the bwtfind array needed for inverting the BWT.
#[pyfunction]
pub fn bwtfind(py: Python<'_>, bwt: PyBuffer<u8>, alphabet: &crate::alphabets::Alphabet) -> PyResult<Vec<usize>> {
    let bwt = buffer_to_vec(py, &bwt)?;
    if bwt.is_empty() {
        return err("bwt cannot be empty");
    }
    if alphabet.is_empty_inner() {
        return err("alphabet cannot be empty");
    }
    Ok(bio::data_structures::bwt::bwtfind(&bwt, alphabet.inner()))
}

/// An occurrence array implementation.
///
/// Counts occurrences of each symbol in the BWT at sampling rate `k`.
#[pyclass(name = "Occ", module = "roquefort")]
pub struct Occ {
    inner: bio::data_structures::bwt::Occ,
    bwt: Vec<u8>,
}

impl Occ {
    /// Access the inner Rust `Occ` (used by the sampled suffix array).
    pub(crate) fn inner(&self) -> &bio::data_structures::bwt::Occ {
        &self.inner
    }
}

#[pymethods]
impl Occ {
    /// Create a new occurrence array for the given BWT.
    ///
    /// `k` is the sampling rate (>= 1). `alphabet` must be non-empty.
    #[new]
    #[pyo3(signature = (bwt, k, alphabet))]
    fn new(
        py: Python<'_>,
        bwt: PyBuffer<u8>,
        k: u32,
        alphabet: &crate::alphabets::Alphabet,
    ) -> PyResult<Self> {
        let bwt = buffer_to_vec(py, &bwt)?;
        if bwt.is_empty() {
            return err("bwt cannot be empty");
        }
        if k == 0 {
            return err("k must be >= 1");
        }
        if alphabet.is_empty_inner() {
            return err("alphabet cannot be empty");
        }
        let inner = bio::data_structures::bwt::Occ::new(&bwt, k, alphabet.inner());
        Ok(Occ { inner, bwt })
    }

    /// Get the occurrence count of symbol `a` in BWT[..r+1].
    fn get(&self, r: usize, a: u8) -> PyResult<usize> {
        if r >= self.bwt.len() {
            return err(format!(
                "index out of range ({} >= {})",
                r,
                self.bwt.len()
            ));
        }
        Ok(self.inner.get(&self.bwt, r, a))
    }

    fn __repr__(&self) -> String {
        format!("Occ(len={})", self.bwt.len())
    }
}
