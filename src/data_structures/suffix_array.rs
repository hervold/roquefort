// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrappers for the rust-bio suffix array algorithms.

use pyo3::prelude::*;

use crate::errors::err;
use crate::seq::Seq;

/// Construct the suffix array for `text` (SAIS algorithm).
///
/// The text must end with a sentinel symbol (lexicographically smallest),
/// e.g. `$`. Returns a list of suffix positions.
#[pyfunction]
pub fn suffix_array(text: Seq) -> PyResult<Vec<usize>> {
    if text.bytes.is_empty() {
        return err("text cannot be empty");
    }
    Ok(bio::data_structures::suffix_array::suffix_array(&text.bytes))
}

/// Construct the LCP array for `text` given its suffix array `pos`.
///
/// `pos` is the suffix array (a list of positions). Returns the decompressed
/// LCP array (a list of signed values; -1 marks positions without a
/// predecessor).
#[pyfunction]
pub fn lcp(text: Seq, pos: Vec<usize>) -> PyResult<Vec<isize>> {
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
    let lcp = bio::data_structures::suffix_array::lcp(&text.bytes, &pos);
    Ok(lcp.decompress())
}

/// Calculate all locally shortest unique substrings from a suffix array and
/// LCP array.
///
/// `pos` is the suffix array and `lcp` the decompressed LCP array (both
/// lists of ints). Returns a list of the shortest unique substring lengths
/// (or `None` where no unique substring starts at the position).
#[pyfunction]
pub fn shortest_unique_substrings(pos: Vec<usize>, lcp: Vec<isize>) -> PyResult<Vec<Option<usize>>> {
    if lcp.len() != pos.len() && lcp.len() != pos.len() + 1 {
        return err(format!(
            "suffix array length ({}) does not match LCP array length ({})",
            pos.len(),
            lcp.len()
        ));
    }
    let mut lcp_arr = bio::data_structures::smallints::SmallInts::<i8, isize>::new();
    for &v in &lcp {
        lcp_arr.push(v);
    }
    let sus = bio::data_structures::suffix_array::shortest_unique_substrings(
        &pos,
        &lcp_arr,
    );
    Ok(sus)
}

/// A sampled suffix array.
///
/// Samples the suffix array at the given rate, reconstructing positions via
/// the BWT/less/occ tables. Owns the underlying data structures.
#[pyclass(name = "SampledSuffixArray", module = "roquefort")]
pub struct SampledSuffixArray {
    inner: bio::data_structures::suffix_array::SampledSuffixArray<
        Vec<u8>,
        Vec<usize>,
        bio::data_structures::bwt::Occ,
    >,
}

#[pymethods]
impl SampledSuffixArray {
    /// Get the suffix position at index `i`, or `None` if `i` is out of range.
    fn get(&self, i: usize) -> Option<usize> {
        use bio::data_structures::suffix_array::SuffixArray;
        self.inner.get(i)
    }

    /// Number of entries in the suffix array.
    fn len(&self) -> usize {
        use bio::data_structures::suffix_array::SuffixArray;
        self.inner.len()
    }

    fn __len__(&self) -> usize {
        use bio::data_structures::suffix_array::SuffixArray;
        self.inner.len()
    }

    /// The sampling rate used to build this structure.
    fn sampling_rate(&self) -> usize {
        self.inner.sampling_rate()
    }

    fn __repr__(&self) -> String {
        format!(
            "SampledSuffixArray(len={}, sampling_rate={})",
            self.len(),
            self.sampling_rate()
        )
    }
}

/// Sample the suffix array at the given rate.
///
/// `text`, `bwt`, `less` and `occ` are the structures built from the text
/// (see `suffix_array`, `bwt`, `less` and `Occ`). `sampling_rate` must be >= 1.
#[pyfunction]
#[pyo3(signature = (text, bwt, less, occ, sampling_rate))]
pub fn sampled_suffix_array(
    text: Seq,
    bwt: Seq,
    less: Vec<usize>,
    occ: &crate::data_structures::bwt::Occ,
    sampling_rate: usize,
) -> PyResult<SampledSuffixArray> {
    if text.bytes.is_empty() {
        return err("text cannot be empty");
    }
    if sampling_rate == 0 {
        return err("sampling_rate must be >= 1");
    }
    if bwt.bytes.len() != text.bytes.len() {
        return err(format!(
            "BWT length ({}) does not match text length ({})",
            bwt.bytes.len(),
            text.bytes.len()
        ));
    }
    use bio::data_structures::suffix_array::SuffixArray;
    let sa = bio::data_structures::suffix_array::suffix_array(&text.bytes);
    let sampled = sa.sample(
        &text.bytes,
        bwt.bytes.clone(),
        less.clone(),
        occ.inner().clone(),
        sampling_rate,
    );
    Ok(SampledSuffixArray { inner: sampled })
}
