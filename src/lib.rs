// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! roquefort — a Pythonic wrapper for the rust-bio bioinformatics library.

mod alignment;
mod errors;
mod pattern_matching;

use pyo3::prelude::*;

#[pymodule]
fn _roquefort(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<pattern_matching::KMP>()?;
    m.add_class::<pattern_matching::Horspool>()?;
    m.add_class::<pattern_matching::ShiftAnd>()?;
    m.add_class::<pattern_matching::BOM>()?;
    m.add_class::<pattern_matching::BNDM>()?;
    m.add_class::<pattern_matching::Ukkonen>()?;
    m.add_class::<pattern_matching::Myers>()?;
    m.add_class::<pattern_matching::MyersBuilder>()?;

    // Alignment
    m.add_class::<alignment::Scoring>()?;
    m.add_class::<alignment::Alignment>()?;
    m.add_class::<alignment::Aligner>()?;
    m.add_class::<alignment::BandedAligner>()?;
    m.add_class::<alignment::poa::PoaAlignment>()?;
    m.add_class::<alignment::poa::POAAligner>()?;
    m.add_class::<alignment::sparse::SparseAlignmentResult>()?;

    m.add_function(wrap_pyfunction!(alignment::distance::hamming, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::distance::simd_hamming, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::distance::levenshtein, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::distance::simd_levenshtein, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::distance::bounded_levenshtein, m)?)?;

    m.add_function(wrap_pyfunction!(alignment::sparse::find_kmer_matches, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::sparse::hash_kmers, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::sparse::lcskpp, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::sparse::sdpkpp, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::sparse::sdpkpp_union_lcskpp_path, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::sparse::expand_kmer_matches, m)?)?;

    Ok(())
}
