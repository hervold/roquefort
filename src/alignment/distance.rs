// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrappers for the rust-bio distance functions.

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;

use crate::errors::err;
use crate::pattern_matching::buffer_to_vec;

use bio::alignment::distance::{self, simd};

/// Hamming distance between two strings (scalar).
///
/// The two strings must be the same length.
#[pyfunction]
pub fn hamming(py: Python<'_>, x: PyBuffer<u8>, y: PyBuffer<u8>) -> PyResult<u64> {
    let x = buffer_to_vec(py, &x)?;
    let y = buffer_to_vec(py, &y)?;
    if x.len() != y.len() {
        return err(format!(
            "hamming distance cannot be calculated for texts of different length ({}!={})",
            x.len(),
            y.len()
        ));
    }
    Ok(distance::hamming(x.as_slice(), y.as_slice()))
}

/// SIMD-accelerated Hamming distance between two strings.
///
/// The two strings must be the same length.
#[pyfunction]
pub fn simd_hamming(py: Python<'_>, x: PyBuffer<u8>, y: PyBuffer<u8>) -> PyResult<u64> {
    let x = buffer_to_vec(py, &x)?;
    let y = buffer_to_vec(py, &y)?;
    if x.len() != y.len() {
        return err(format!(
            "simd hamming distance cannot be calculated for texts of different length ({}!={})",
            x.len(),
            y.len()
        ));
    }
    Ok(simd::hamming(x.as_slice(), y.as_slice()))
}

/// Levenshtein (edit) distance between two strings (scalar).
#[pyfunction]
pub fn levenshtein(py: Python<'_>, x: PyBuffer<u8>, y: PyBuffer<u8>) -> PyResult<u32> {
    let x = buffer_to_vec(py, &x)?;
    let y = buffer_to_vec(py, &y)?;
    Ok(distance::levenshtein(x.as_slice(), y.as_slice()))
}

/// SIMD-accelerated Levenshtein (edit) distance between two strings.
#[pyfunction]
pub fn simd_levenshtein(py: Python<'_>, x: PyBuffer<u8>, y: PyBuffer<u8>) -> PyResult<u32> {
    let x = buffer_to_vec(py, &x)?;
    let y = buffer_to_vec(py, &y)?;
    Ok(simd::levenshtein(x.as_slice(), y.as_slice()))
}

/// SIMD-accelerated bounded Levenshtein (edit) distance between two strings.
///
/// Returns `None` if the distance is greater than `k`.
#[pyfunction]
pub fn bounded_levenshtein(
    py: Python<'_>,
    x: PyBuffer<u8>,
    y: PyBuffer<u8>,
    k: u32,
) -> PyResult<Option<u32>> {
    let x = buffer_to_vec(py, &x)?;
    let y = buffer_to_vec(py, &y)?;
    Ok(simd::bounded_levenshtein(x.as_slice(), y.as_slice(), k))
}
