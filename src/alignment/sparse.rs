// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrappers for the rust-bio sparse alignment algorithms.

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::err;
use crate::pattern_matching::buffer_to_vec;

use bio::alignment::sparse::{
    self, SparseAlignmentResult as RustSparseAlignmentResult,
};

/// The result of a sparse alignment.
#[pyclass(name = "SparseAlignmentResult", module = "roquefort")]
pub struct SparseAlignmentResult {
    inner: RustSparseAlignmentResult,
}

impl SparseAlignmentResult {
    fn new(inner: RustSparseAlignmentResult) -> Self {
        SparseAlignmentResult { inner }
    }
}

#[pymethods]
impl SparseAlignmentResult {
    /// The path, as a vector of indices into the input matches vector.
    #[getter]
    fn path(&self) -> Vec<usize> {
        self.inner.path.clone()
    }

    /// The score of the path (number of bases covered by the matched k-mers).
    #[getter]
    fn score(&self) -> u32 {
        self.inner.score
    }

    /// The full DP vector (may generally be ignored).
    #[getter]
    fn dp_vector(&self) -> Vec<(u32, i32)> {
        self.inner.dp_vector.clone()
    }

    fn __eq__(&self, other: &SparseAlignmentResult) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!("SparseAlignmentResult(score={}, path={:?})", self.inner.score, self.inner.path)
    }
}

/// Check that the matches are sorted (strictly increasing), as required by
/// the sparse DP routines.
fn check_sorted_matches(matches: &[(u32, u32)]) -> PyResult<()> {
    for i in 1..matches.len() {
        if !(matches[i - 1] < matches[i]) {
            return err("incoming matches must be sorted");
        }
    }
    Ok(())
}

/// Find all matches of length `k` between two strings.
///
/// Returns a list of `(x, y)` tuples (positions in seq1 and seq2).
#[pyfunction]
pub fn find_kmer_matches(
    py: Python<'_>,
    seq1: PyBuffer<u8>,
    seq2: PyBuffer<u8>,
    k: usize,
) -> PyResult<Vec<(u32, u32)>> {
    let seq1 = buffer_to_vec(py, &seq1)?;
    let seq2 = buffer_to_vec(py, &seq2)?;
    Ok(sparse::find_kmer_matches(seq1.as_slice(), seq2.as_slice(), k))
}

/// Creates a hash map containing all the k-mers in the sequence.
///
/// Returns a dict mapping each k-mer (`bytes`) to the list of positions where
/// it occurs.
#[pyfunction]
pub fn hash_kmers(
    py: Python<'_>,
    seq: PyBuffer<u8>,
    k: usize,
) -> PyResult<Py<PyDict>> {
    let seq = buffer_to_vec(py, &seq)?;
    let map = sparse::hash_kmers(seq.as_slice(), k);
    let dict = PyDict::new(py);
    for (kmer, positions) in map {
        dict.set_item(kmer.to_vec(), positions)?;
    }
    Ok(dict.into())
}

/// Sparse DP routine for Longest Common Subsequence in length-k substrings
/// (LCSk++).
#[pyfunction]
pub fn lcskpp(
    matches: Vec<(u32, u32)>,
    k: usize,
) -> PyResult<SparseAlignmentResult> {
    check_sorted_matches(&matches)?;
    Ok(SparseAlignmentResult::new(sparse::lcskpp(
        matches.as_slice(),
        k,
    )))
}

/// Sparse DP routine generalizing LCSk++ to penalize alignment gaps.
#[pyfunction]
pub fn sdpkpp(
    matches: Vec<(u32, u32)>,
    k: usize,
    match_score: u32,
    gap_open: i32,
    gap_extend: i32,
) -> PyResult<SparseAlignmentResult> {
    check_sorted_matches(&matches)?;
    if gap_open > 0 || gap_extend > 0 {
        return err("gap parameters cannot be positive");
    }
    Ok(SparseAlignmentResult::new(sparse::sdpkpp(
        matches.as_slice(),
        k,
        match_score,
        gap_open,
        gap_extend,
    )))
}

/// The union of the LCSk++ path and the SDP path.
#[pyfunction]
pub fn sdpkpp_union_lcskpp_path(
    matches: Vec<(u32, u32)>,
    k: usize,
    match_score: u32,
    gap_open: i32,
    gap_extend: i32,
) -> PyResult<Vec<usize>> {
    check_sorted_matches(&matches)?;
    if gap_open > 0 || gap_extend > 0 {
        return err("gap parameters cannot be positive");
    }
    Ok(sparse::sdpkpp_union_lcskpp_path(
        matches.as_slice(),
        k,
        match_score,
        gap_open,
        gap_extend,
    ))
}

/// Expand k-mer matches allowing up to `allowed_mismatches` mismatches.
#[pyfunction]
pub fn expand_kmer_matches(
    py: Python<'_>,
    seq1: PyBuffer<u8>,
    seq2: PyBuffer<u8>,
    k: usize,
    matches: Vec<(u32, u32)>,
    allowed_mismatches: usize,
) -> PyResult<Vec<(u32, u32)>> {
    let seq1 = buffer_to_vec(py, &seq1)?;
    let seq2 = buffer_to_vec(py, &seq2)?;
    check_sorted_matches(&matches)?;
    Ok(sparse::expand_kmer_matches(
        seq1.as_slice(),
        seq2.as_slice(),
        k,
        matches.as_slice(),
        allowed_mismatches,
    ))
}
