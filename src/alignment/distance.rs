// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrappers for the rust-bio distance functions.

use pyo3::prelude::*;

use crate::errors::err;
use crate::seq::Seq;

use bio::alignment::distance::{self, simd};

/// Hamming distance between two strings (scalar).
///
/// The two strings must be the same length.
#[pyfunction]
pub fn hamming(x: Seq, y: Seq) -> PyResult<u64> {
    if x.bytes.len() != y.bytes.len() {
        return err(format!(
            "hamming distance cannot be calculated for texts of different length ({}!={})",
            x.bytes.len(),
            y.bytes.len()
        ));
    }
    Ok(distance::hamming(x.bytes.as_slice(), y.bytes.as_slice()))
}

/// SIMD-accelerated Hamming distance between two strings.
///
/// The two strings must be the same length.
#[pyfunction]
pub fn simd_hamming(x: Seq, y: Seq) -> PyResult<u64> {
    if x.bytes.len() != y.bytes.len() {
        return err(format!(
            "simd hamming distance cannot be calculated for texts of different length ({}!={})",
            x.bytes.len(),
            y.bytes.len()
        ));
    }
    Ok(simd::hamming(x.bytes.as_slice(), y.bytes.as_slice()))
}

/// Levenshtein (edit) distance between two strings (scalar).
#[pyfunction]
pub fn levenshtein(x: Seq, y: Seq) -> PyResult<u32> {
    Ok(distance::levenshtein(x.bytes.as_slice(), y.bytes.as_slice()))
}

/// SIMD-accelerated Levenshtein (edit) distance between two strings.
#[pyfunction]
pub fn simd_levenshtein(x: Seq, y: Seq) -> PyResult<u32> {
    Ok(simd::levenshtein(x.bytes.as_slice(), y.bytes.as_slice()))
}

/// SIMD-accelerated bounded Levenshtein (edit) distance between two strings.
///
/// Returns `None` if the distance is greater than `k`.
#[pyfunction]
pub fn bounded_levenshtein(x: Seq, y: Seq, k: u32) -> PyResult<Option<u32>> {
    Ok(simd::bounded_levenshtein(x.bytes.as_slice(), y.bytes.as_slice(), k))
}
