// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrappers for the rust-bio BWT algorithms.

use pyo3::prelude::*;

use crate::errors::err;
use crate::seq::Seq;

/// Calculate the Burrows-Wheeler transform of `text` given its suffix array `pos`.
#[pyfunction]
pub fn bwt<'py>(
    py: Python<'py>,
    text: Seq,
    pos: Vec<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    if text.bytes.is_empty() {
        return err("text cannot be empty");
    }
    if text.bytes.len() != pos.len() {
        return err(format!(
            "text length ({}) does not match suffix array length ({})",
            text.bytes.len(),
            pos.len()
        ));
    }
    let bytes = bio::data_structures::bwt::bwt(&text.bytes, pos.as_slice());
    Seq {
        bytes,
        echo: text.echo,
    }
    .to_py(py)
}

/// Invert a BWT back into the original text.
///
/// Only works if the last sentinel in the original text is unique and
/// lexicographically the smallest.
#[pyfunction]
pub fn invert_bwt<'py>(
    py: Python<'py>,
    bwt: Seq,
) -> PyResult<Bound<'py, PyAny>> {
    if bwt.bytes.is_empty() {
        return err("bwt cannot be empty");
    }
    let bytes = bio::data_structures::bwt::invert_bwt(&bwt.bytes);
    Seq {
        bytes,
        echo: bwt.echo,
    }
    .to_py(py)
}

/// Calculate the less array for a given BWT.
#[pyfunction]
pub fn less(bwt: Seq, alphabet: &crate::alphabets::Alphabet) -> PyResult<Vec<usize>> {
    if bwt.bytes.is_empty() {
        return err("bwt cannot be empty");
    }
    if alphabet.is_empty_inner() {
        return err("alphabet cannot be empty");
    }
    Ok(bio::data_structures::bwt::less(&bwt.bytes, alphabet.inner()))
}

/// Calculate the bwtfind array needed for inverting the BWT.
#[pyfunction]
pub fn bwtfind(bwt: Seq, alphabet: &crate::alphabets::Alphabet) -> PyResult<Vec<usize>> {
    if bwt.bytes.is_empty() {
        return err("bwt cannot be empty");
    }
    if alphabet.is_empty_inner() {
        return err("alphabet cannot be empty");
    }
    Ok(bio::data_structures::bwt::bwtfind(&bwt.bytes, alphabet.inner()))
}

/// An occurrence array implementation.
///
/// Counts occurrences of each symbol in the BWT at sampling rate `k`.
#[pyclass(name = "Occ", module = "roquefort")]
pub struct Occ {
    inner: bio::data_structures::bwt::Occ,
    bwt: Seq,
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
        bwt: Seq,
        k: u32,
        alphabet: &crate::alphabets::Alphabet,
    ) -> PyResult<Self> {
        if bwt.bytes.is_empty() {
            return err("bwt cannot be empty");
        }
        if k == 0 {
            return err("k must be >= 1");
        }
        if alphabet.is_empty_inner() {
            return err("alphabet cannot be empty");
        }
        let inner = bio::data_structures::bwt::Occ::new(&bwt.bytes, k, alphabet.inner());
        Ok(Occ { inner, bwt })
    }

    /// Get the occurrence count of symbol `a` in BWT[..r+1].
    fn get(&self, r: usize, a: u8) -> PyResult<usize> {
        if r >= self.bwt.bytes.len() {
            return err(format!(
                "index out of range ({} >= {})",
                r,
                self.bwt.bytes.len()
            ));
        }
        Ok(self.inner.get(&self.bwt.bytes, r, a))
    }

    fn __repr__(&self) -> String {
        format!("Occ(len={})", self.bwt.bytes.len())
    }
}
