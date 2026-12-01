// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio `WaveletMatrix`.

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;

use crate::errors::err;
use crate::pattern_matching::buffer_to_vec;

/// A wavelet matrix for a DNA alphabet plus sentinel symbol.
///
/// Note: the DNA2INT table used by rust-bio covers bytes 0-127; symbols
/// outside that range are rejected.
#[pyclass(name = "WaveletMatrix", module = "roquefort")]
pub struct WaveletMatrix {
    inner: bio::data_structures::wavelet_matrix::WaveletMatrix,
    width: usize,
}

#[pymethods]
impl WaveletMatrix {
    /// Construct a new wavelet matrix for the given text.
    #[new]
    #[pyo3(signature = (text))]
    fn new(py: Python<'_>, text: PyBuffer<u8>) -> PyResult<Self> {
        let text = buffer_to_vec(py, &text)?;
        if text.is_empty() {
            return err("text cannot be empty");
        }
        if let Some(&c) = text.iter().find(|&&c| c > 127) {
            return err(format!(
                "symbol {} is out of range (0..=127)",
                c
            ));
        }
        let inner = bio::data_structures::wavelet_matrix::WaveletMatrix::new(&text);
        Ok(WaveletMatrix {
            width: text.len(),
            inner,
        })
    }

    /// Number of occurrences of symbol `val` in the text up to position `p` (inclusive).
    ///
    /// `p` must be in range `0..width`. Raises `ValueError` otherwise.
    fn rank(&self, val: u8, p: usize) -> PyResult<u64> {
        if p >= self.width {
            return err(format!(
                "invalid p ({} >= width {})",
                p,
                self.width
            ));
        }
        Ok(self.inner.rank(val, p as u64))
    }

    /// The width (length of the text).
    fn width(&self) -> usize {
        self.width
    }

    fn __repr__(&self) -> String {
        format!("WaveletMatrix(width={})", self.width)
    }
}
